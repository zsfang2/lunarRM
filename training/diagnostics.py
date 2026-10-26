"""Paired fixed-val plots and measured inference costs from saved prediction maps."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from data.features import BAND_FREQUENCIES_HZ
from training.benchmark import benchmark_case, model_size, runtime_info
from training.config import resolve_config
from training.frequency_checkpoint import load_inference
from training.prediction import destination, export_template, publish, read_manifest, sha256
from training.provenance import code_identity
from training.reporting import fixed_indices


SAMPLE_IDS = ("00016_00", "00124_00")
BANDS = ("415", "58")
METHODS = ("B", "C")
INVALID_COLOR = "#d0d0d0"


def paired_arrays(items, prediction):
    if set(items) != set(BANDS) or prediction.shape != (2, 2, 256, 256) or not np.isfinite(prediction).all():
        raise ValueError("paired diagnostics require B/C complete two-band maps")
    reference = items["415"]
    for band in BANDS:
        item = items[band]
        if (item["band"] != band or item["split"] != "val" or
                any(item[k] != reference[k] for k in ("sample_id", "terrain_id", "tx_row", "tx_col")) or
                not torch.equal(item["raw_dem_m"], reference["raw_dem_m"])):
            raise ValueError("paired sample identity, Tx or DEM mismatch")
    masks = np.stack([items[b]["valid_mask"][0].numpy() for b in BANDS])
    target = np.stack([items[b]["target_db"][0].numpy() for b in BANDS]).astype(np.float64)
    if masks.shape != (2,256,256) or masks.dtype != bool or target.shape != masks.shape:
        raise ValueError("invalid diagnostic supervision shape/type")
    if not np.isfinite(target[masks]).all():
        raise ValueError("non-finite valid diagnostic target")
    target[~masks] = np.nan
    error = np.full(prediction.shape, np.nan)
    for method in range(2):
        error[method][masks] = np.abs(prediction[method][masks].astype(np.float64)-target[masks])
    intersection = masks[0] & masks[1]
    gt_diff = np.full((256,256), np.nan)
    gt_diff[intersection] = target[1][intersection]-target[0][intersection]
    pred_diff = prediction[:,1].astype(np.float64)-prediction[:,0]
    row, col = reference["tx_row"], reference["tx_col"]
    if not 0 <= row < 256 or not 0 <= col < 256:
        raise ValueError("diagnostic Tx outside raster")
    profile_prediction = prediction[:,:,row].astype(np.float64)
    profile_prediction[:,~masks[:,row]] = np.nan
    profile_difference = pred_diff[:,row].copy()
    profile_difference[:,~intersection[row]] = np.nan
    return {"prediction_db": prediction, "target_db": target, "valid_mask": masks,
            "absolute_error_db": error, "intersection_mask": intersection,
            "prediction_difference_db": pred_diff, "gt_difference_db": gt_diff,
            "profile_prediction_db": profile_prediction, "profile_target_db": target[:,row],
            "profile_error_db": error[:,:,row], "profile_prediction_difference_db": profile_difference,
            "profile_gt_difference_db": gt_diff[row], "profile_valid_mask": masks[:,row],
            "profile_intersection_mask": intersection[row], "profile_row": np.array(row),
            "tx_col": np.array(col), "profile_column_m": np.arange(256),
            "sample_id": np.array(reference["sample_id"]), "bands": np.array(BANDS),
            "methods": np.array(METHODS), "dem_m": reference["raw_dem_m"][0].numpy()}


def shared_limits(pairs):
    def extrema(keys):
        values = [a[key][np.isfinite(a[key])] for a in pairs for key in keys]
        values = [v for v in values if v.size]
        return (min(float(v.min()) for v in values), max(float(v.max()) for v in values)) if values else (0.,1.)
    low, high = extrema(("prediction_db", "target_db"))
    _, error = extrema(("absolute_error_db",))
    dlow, dhigh = extrema(("prediction_difference_db", "gt_difference_db"))
    extent = max(abs(dlow),abs(dhigh),1.)
    return {"pathloss_db": [low, max(high, low+1.)], "absolute_error_db": [0.,max(error,1.)],
            "difference_db": [-extent,extent], "mask": [0,1]}


def render_pair(arrays, limits, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels=[]
    for band_index, label in enumerate(("415 MHz", "5775 MHz")):
        panels.extend([(arrays["target_db"][band_index], f"GT {label}", "pathloss_db"),
                       (arrays["prediction_db"][0,band_index], f"B {label}", "pathloss_db"),
                       (arrays["prediction_db"][1,band_index], f"C {label}", "pathloss_db"),
                       (arrays["valid_mask"][band_index], f"Valid mask {label}", "mask")])
    for band_index, label in enumerate(("415 MHz", "5775 MHz")):
        panels.extend((arrays["absolute_error_db"][m,band_index], f"{method} absolute error {label}", "absolute_error_db")
                      for m,method in enumerate(METHODS))
    panels.extend([(arrays["gt_difference_db"], "GT 5775 - 415 MHz (intersection)", "difference_db"),
                   (arrays["prediction_difference_db"][0], "B 5775 - 415 MHz (full map)", "difference_db"),
                   (arrays["prediction_difference_db"][1], "C 5775 - 415 MHz (full map)", "difference_db"),
                   (arrays["intersection_mask"], "Two-band valid intersection", "mask")])
    fig,axes=plt.subplots(4,4,figsize=(16,14),constrained_layout=True)
    color_maps = {"difference_db": "coolwarm", "mask": "gray_r"}
    try:
        for ax,(value,title,quantity) in zip(axes.flat,panels):
            cmap=plt.get_cmap(color_maps.get(quantity, "viridis")).with_extremes(bad=INVALID_COLOR)
            im=ax.imshow(np.ma.masked_invalid(value),origin="upper",cmap=cmap,
                         vmin=limits[quantity][0],vmax=limits[quantity][1])
            ax.axhline(int(arrays["profile_row"]),color="white",linestyle=":",linewidth=.6)
            ax.set_title(title,fontsize=9)
            ax.set_xlabel("column"); ax.set_ylabel("row")
            fig.colorbar(im,ax=ax,label="valid=1" if quantity=="mask" else "dB",shrink=.8)
        fig.suptitle(f"{arrays['sample_id']} | fixed val functional subset | gray = invalid GT/error")
        fig.savefig(str(stem)+"-maps.png",dpi=120)
    finally:
        plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(13,10),constrained_layout=True)
    try:
        x=arrays["profile_column_m"]
        for band_index, ax in enumerate(axes[:2]):
            ax.plot(x,arrays["profile_target_db"][band_index],color="black",label="GT",linewidth=1.5)
            for method_index,method in enumerate(METHODS):
                ax.plot(x,arrays["profile_prediction_db"][method_index,band_index],label=method,
                        linestyle="-" if method_index==0 else "--")
            ax.set_ylim(limits["pathloss_db"])
            ax.set_title(("415 MHz", "5775 MHz")[band_index])
        axes[2].plot(x,arrays["profile_gt_difference_db"],color="black",label="GT",linewidth=1.5)
        for method_index,method in enumerate(METHODS):
            axes[2].plot(x,arrays["profile_prediction_difference_db"][method_index],label=method,
                         linestyle="-" if method_index==0 else "--")
        axes[2].set_ylim(limits["difference_db"])
        axes[2].set_title("5775 - 415 MHz, valid intersection only")
        for ax,valid in zip(axes,[*arrays["profile_valid_mask"],arrays["profile_intersection_mask"]]):
            ax.fill_between(x,0,1,where=~valid,transform=ax.get_xaxis_transform(),color=INVALID_COLOR,step="mid")
            ax.axvline(int(arrays["tx_col"]),color="red",linestyle=":",label="Tx column")
            ax.set_xlabel("column position (m)"); ax.set_ylabel("dB"); ax.legend()
        fig.suptitle(f"{arrays['sample_id']} | fixed Tx row {int(arrays['profile_row'])} | gray = invalid")
        fig.savefig(str(stem)+"-profiles.png",dpi=120)
    finally:
        plt.close(fig)


def run_diagnostics(manifest_b, manifest_c, *, output_dir, data_root=None, device="cpu",
                    warmups=5, repeats=20, template=None):
    start=time.perf_counter()
    paths={"B":Path(manifest_b).resolve(), "C":Path(manifest_c).resolve()}
    sources={method:read_manifest(path) for method,path in paths.items()}
    source_read_seconds=time.perf_counter()-start
    models,datasets,states={}, {}, {}
    loading={}
    for method,(manifest,records) in sources.items():
        if manifest["split"]!="val" or set(SAMPLE_IDS)-set(manifest["sample_ids"]):
            raise ValueError("diagnostics require the fixed published val sample IDs")
        checkpoint=Path(manifest["checkpoint"]["path"])
        if sha256(checkpoint)!=manifest["checkpoint"]["sha256"]:
            raise ValueError("diagnostic checkpoint identity mismatch")
        start=time.perf_counter()
        model,dataset,state=load_inference(checkpoint,data_root=data_root,split="val",device=device,supervised=True)
        loading[method]=time.perf_counter()-start
        expected="geometry_residual" if method=="B" else "frequency_film"
        if (state["config"]["experiment"]!=expected or dataset.input_identity!=manifest["input_identity"] or
                dataset.normalization.identity!=manifest["normalization_id"]):
            raise ValueError("diagnostic method/input/normalization identity mismatch")
        models[method],datasets[method],states[method]=model,dataset,state
    if (datasets["B"].input_identity!=datasets["C"].input_identity or
            datasets["B"].supervision_identity!=datasets["C"].supervision_identity or
            datasets["B"].normalization.identity!=datasets["C"].normalization.identity):
        raise ValueError("B/C input/supervision/normalization identities differ")
    output_dir=destination(output_dir,datasets["B"].root)
    output_dir.mkdir(parents=True)
    pairs=[]
    items_by_id={}
    start=time.perf_counter()
    for sid in SAMPLE_IDS:
        identities=[{"sample_id":sid,"band":band} for band in BANDS]
        indices=fixed_indices(datasets["B"],identities)
        items={band:datasets["B"][index] for band,index in zip(BANDS,indices)}
        for band,item in items.items():
            if item["sample_id"]!=sid or item["band"]!=band:
                raise ValueError("diagnostic traversal identity mismatch")
        prediction=np.stack([np.stack([np.load(sources[m][1][(b,sid)],allow_pickle=False)[0] for b in BANDS]) for m in METHODS])
        pairs.append(paired_arrays(items,prediction))
        items_by_id[sid]=items
    data_read_seconds=time.perf_counter()-start
    limits=shared_limits(pairs)
    report={"format_version":1, "scope":"fixed val functional subset; no formal accuracy comparison",
            "sample_ids":list(SAMPLE_IDS), "bands_hz":BAND_FREQUENCIES_HZ, "methods":list(METHODS),
            "profile":"Tx row selected before rendering; local column coordinate in metres",
            "profile_rows":{str(a["sample_id"]):int(a["profile_row"]) for a in pairs},
            "limits":limits, "invalid_color":INVALID_COLOR,
            "mask_policy":"GT/error/profiles masked per band; GT difference and difference profiles use intersection; prediction difference maps cover full raster",
            "sources":{m:{"manifest":str(paths[m]),"manifest_sha256":sha256(paths[m]),
                          "checkpoint":sources[m][0]["checkpoint"],"normalization_id":datasets[m].normalization.identity}
                       for m in METHODS},
            "input_identity":datasets["B"].input_identity,"supervision_identity":datasets["B"].supervision_identity,
            "runtime":runtime_info(device), "costs":{}, "io_seconds":{
                "manifest_maps_read_and_hash":source_read_seconds,"checkpoint_dataset_load":loading,
                "selected_maps_supervision_read_and_prepare":data_read_seconds},
            "io_note":"wall clock including OS-cached reads; not cold-storage latency; all I/O outside inference timing",
            "code_identity":code_identity()}
    start=time.perf_counter()
    for ordinal,arrays in enumerate(pairs):
        stem=output_dir/f"sample-{ordinal:02d}"
        publish(str(stem)+".npz",lambda stream,a=arrays:np.savez_compressed(stream,**a))
        render_pair(arrays,limits,stem)
    report["io_seconds"]["numeric_arrays_and_plots_write"]=time.perf_counter()-start
    for method in METHODS:
        dataset,model,state=datasets[method],models[method],states[method]
        cfg=resolve_config(overrides=state["config"])
        costs={"size":model_size(model,sources[method][0]["checkpoint"]["path"],output_dir/f"{method}-state_dict.pt"),"cases":[]}
        for ordinal,sid in enumerate(SAMPLE_IDS):
            item=items_by_id[sid]["415"]
            # Materialize only raw DEM/Tx before timers. Every timed pipeline rebuilds its features.
            start=time.perf_counter()
            dem=np.array(dataset.raw_dataset.store.array("hm")[item["hm_row"]],dtype=np.float32,copy=True)
            raw_read_seconds=time.perf_counter()-start
            for band in BANDS:
                measured,value=benchmark_case(model,dem,(item["tx_row"],item["tx_col"]),band,
                                              dataset.normalization,cfg,device=device,warmups=warmups,repeats=repeats)
                measured.update(sample_id=sid,raw_dem_materialization_seconds=raw_read_seconds)
                start=time.perf_counter()
                output=output_dir/f"{method}-{ordinal:02d}-{band}-timed.npy"
                publish(output,lambda stream,v=value:np.save(stream,v,allow_pickle=False))
                measured["map_write_seconds"]=time.perf_counter()-start
                measured["output_path"]=output.name
                saved=np.load(sources[method][1][(band,sid)],allow_pickle=False)
                measured["batch1_vs_saved_map_max_abs_db"]=float(np.max(np.abs(value-saved)))
                costs["cases"].append(measured)
        if template is not None:
            start=time.perf_counter()
            costs["csv_export"]=export_template(paths[method],template,output_dir/f"{method}-template.csv")
            costs["csv_export"]["seconds_including_validation_and_io"]=time.perf_counter()-start
        else:
            costs["csv_export"]={"status":"not requested"}
        report["costs"][method]=costs
        costs["aggregate_equal_case_weight"]={}
        for boundary in ("network","raw_to_cpu"):
            durations=[t for case in costs["cases"] for t in case[boundary]["milliseconds"]]
            costs["aggregate_equal_case_weight"][boundary]={"measured_calls":len(durations),
                "median_ms":float(np.median(durations)),"p95_ms":float(np.percentile(durations,95))}
        dataset.validate_inputs()
        if sha256(sources[method][0]["checkpoint"]["path"])!=sources[method][0]["checkpoint"]["sha256"]:
            raise ValueError("checkpoint changed during diagnostics")
    report["artifacts"]={p.name:{"sha256":sha256(p),"bytes":p.stat().st_size} for p in sorted(output_dir.iterdir()) if p.is_file()}
    encoded=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    publish(output_dir/"report.json",lambda stream:stream.write(encoded))
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-b",required=True)
    parser.add_argument("--manifest-c",required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--warmups",type=int,default=5)
    parser.add_argument("--repeats",type=int,default=20)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--template")
    args=parser.parse_args(argv)
    if min(args.warmups,args.repeats,args.threads)<1:
        parser.error("warmups/repeats/threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        report=run_diagnostics(args.manifest_b,args.manifest_c,output_dir=args.output_dir,data_root=args.data_root,
                               device=args.device,warmups=args.warmups,repeats=args.repeats,template=args.template)
    except (ValueError,OSError) as error:
        parser.error(str(error))
    print(json.dumps({"report":str(Path(args.output_dir)/"report.json"),"sample_ids":report["sample_ids"],
                      "device":report["runtime"]["device"]},indent=2))


if __name__=="__main__":
    main()
