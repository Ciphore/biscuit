"""Bundle Project Biscuit v2 code + eval suites into ``training_v2_bundle.tar.gz`` for Colab."""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_OUT = Path(__file__).resolve().parent / "training_v2_bundle.tar.gz"

INCLUDE_PATHS: Tuple[str, ...] = (
    "training/__init__.py",
    "training/bsct_format.py",
    "training/build_eval_suite.py",
    "training/distill_qat_grpo.py",
    "training/fsm_mask.py",
    "training/persona.py",
    "training/synth_dataset.py",
    "training/tools_spec.py",
    "training/verifiers.py",
    "training/vocab_surgery.py",
    "training/data/eval_400.jsonl",
    "training/v2/__init__.py",
    "training/v2/BSCT_V2_SPEC.md",
    "training/v2/biscuit_v2_qwen3_colab.ipynb",
    "training/v2/bsct_v2.py",
    "training/v2/bundle_v2.py",
    "training/v2/eval_world_100.py",
    "training/v2/qwen3_format.py",
    "training/v2/synth_dataset_v2.py",
    "training/v2/train_qwen3_v2.py",
    "training/v2/vocab_surgery_qwen3.py",
    "training/v2/test_v2_pipeline.py",
    "training/v2/data/eval_world_100.jsonl",
)


def build_bundle(output_path: Path = DEFAULT_BUNDLE_OUT) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_path, "w:gz") as tf:
        for rel in INCLUDE_PATHS:
            fpath = REPO_ROOT / rel
            if not fpath.exists():
                raise FileNotFoundError(f"Missing bundle input: {fpath}")
            tf.add(fpath, arcname=rel)
    return output_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Create training_v2_bundle.tar.gz for Colab/Drive.")
    p.add_argument("--output", default=str(DEFAULT_BUNDLE_OUT))
    args = p.parse_args(argv)
    out = build_bundle(Path(args.output))
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
