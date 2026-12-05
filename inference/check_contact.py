# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["dreamscale==0.1.0a399", "numpy", "Pillow", "pyarrow"]
# ///
"""Open a cloud-only session. Optionally predict on a pinned public demonstration."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

from dreamscale_buttons import CONTACT_SLUG, connect

SHARD = "data/chunk-000/file-007.parquet"
SHA256 = "9794bb0acba28ac42d0246a20fb60d89bd516e8de298643d040deedffc7d6272"


def public_sample(root):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    # Check the bytes and parse from the same file handle.
    with (root / SHARD).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(
                "Expected the public button dataset shard at revision 7d364360"
            )
        stream.seek(0)
        columns = [
            "source.episode",
            "source.frame",
            "observation.state",
            "observation.images.wrist",
            "observation.images.side",
        ]
        for batch in pq.ParquetFile(stream).iter_batches(batch_size=8, columns=columns):
            for row in batch.to_pylist():
                if (row["source.episode"], row["source.frame"]) == (9, 40):
                    sample = {"state_deg": row["observation.state"]}
                    for camera in ("wrist", "side"):
                        with Image.open(
                            BytesIO(row[f"observation.images.{camera}"]["bytes"])
                        ) as image:
                            sample[f"{camera}_rgb"] = np.asarray(image.convert("RGB"))
                    return sample
    raise ValueError("Public take 009 frame 40 is missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, help="Local root of the public button dataset"
    )
    args = parser.parse_args()
    sample = public_sample(args.dataset) if args.dataset else None
    with connect(CONTACT_SLUG) as policy:
        print(
            f"Connected to {CONTACT_SLUG} at revision {policy.model_revision}",
            flush=True,
        )
        if sample is not None:
            actions = policy.predict(**sample, button="right")
            if actions.shape != (10, 7):
                raise ValueError(f"Unexpected action shape {actions.shape}")
            print("Received 10 rows of seven joint targets at 15 Hz.")


if __name__ == "__main__":
    main()
