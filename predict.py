"""Predict complete maps from input-only data, or export saved maps to a template."""
import argparse
import json

import torch

from training.prediction import export_template, predict_maps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--manifest", help="export existing maps without loading a model")
    parser.add_argument("--data-root")
    parser.add_argument("--cache-dir")
    parser.add_argument("--profile-backend", choices=("numpy", "torch"), default="numpy",
                        help="torch recomputes path features on --device without a feature cache")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--sample-ids", nargs="+")
    parser.add_argument("--frequency-hz", type=float, help="only compute and export the requested frequency")
    parser.add_argument("--template")
    parser.add_argument("--csv", help="default with prediction: OUTPUT_DIR/predictions.csv")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        if args.manifest:
            if not args.template or not args.csv:
                parser.error("--manifest requires --template and --csv")
            if any((args.data_root, args.split, args.output_dir, args.sample_ids, args.cache_dir,
                    args.profile_backend != "numpy", args.frequency_hz is not None)):
                parser.error("map export does not accept dataset/prediction arguments")
            result = export_template(args.manifest, args.template, args.csv)
        else:
            if not args.split or not args.output_dir:
                parser.error("prediction requires --split and --output-dir")
            torch.set_num_threads(args.threads)
            result = predict_maps(args.checkpoint, data_root=args.data_root, split=args.split,
                                  output_dir=args.output_dir, device=args.device, batch_size=args.batch_size,
                                  sample_ids=args.sample_ids, template=args.template, csv_path=args.csv,
                                  cache_dir=args.cache_dir, profile_backend=args.profile_backend,
                                  frequency_hz=args.frequency_hz)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
