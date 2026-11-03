from argparse import ArgumentParser
from pathlib import Path


def main() -> None:
    parser = ArgumentParser(
        description="Generate 2,000 sampled frames per ClearPose test split."
    )
    parser.add_argument("data_root", type=Path, help="ClearPose dataset directory")
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f"Dataset directory does not exist: {args.data_root}")

    from research.datasets.clearpose import ClearPose
    from research.datasets.clearpose_util import TEST_SET_MAPPING

    # Check every split before writing files to avoid a partial release.
    datasets = []
    for split in TEST_SET_MAPPING:
        dataset = ClearPose(data_root=str(args.data_root), _split=split, sampled=False)
        datasets.append(dataset)

    for dataset in datasets:
        dataset._sample(seed=1337)
        print(
            f"Saved 2,000 samples to {args.data_root / 'samples' / (dataset.split + '.json')}"
        )


if __name__ == "__main__":
    main()
