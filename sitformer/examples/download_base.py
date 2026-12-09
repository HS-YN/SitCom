"""Download the pinned upstream Sortformer file needed by the ASR adapter."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download

    print(
        hf_hub_download(
            repo_id="nvidia/diar_streaming_sortformer_4spk-v2.1",
            filename="diar_streaming_sortformer_4spk-v2.1.nemo",
            revision="fafaab5faa1617a0ca52d38dd3dc4bd636800d3d",
            local_dir=args.output_dir,
        )
    )


if __name__ == "__main__":
    main()
