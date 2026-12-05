"""Frozen Hub inputs for the B601 contact experiment."""

from pathlib import Path

DATASET = "thehanazhang/b601-button-press-pi05"
DATA_REV = "7d36436053fc48d496fdac2ca55f3c7d2cf1b771"
PARENT = "thehanazhang/b601-button-pi05-step-3000"
PARENT_REV = "c64fb03703a0a84153c64ce496d6e4d9a8512949"
CONTACT = "thehanazhang/b601-button-pi05-contact-v1"
CONTACT_REV = "ac422e07b0b7c3d625686468b228de441eefa906"


def fetch(repo, revision, repo_type="model"):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo, revision=revision, repo_type=repo_type))
