"""Run the project notebooks from the repository root and save executed copies.

    python reproduce.py inversebench --smoke
    python reproduce.py inversebench
    python reproduce.py noise --data-root /path/to/ds008065
    python reproduce.py naive --data-root /path/to/ds008065
"""
import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
RUNS = {
    "inversebench": ("diffusion/inversebench/experiments.ipynb", "diffusion/inversebench/results"),
    "noise": ("data_analysis/eeg_noise_analysis_clean.ipynb", "data_analysis/noise_results"),
    "naive": ("deconv/naive_deconvolution_synthetic_real.ipynb", "deconv/naive_results"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=RUNS)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/unet_step140000.pt")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--kernel", default="abr-repro")
    parser.add_argument("--smoke", action="store_true", help="Run the first DAPS reconstruction only.")
    args = parser.parse_args()
    if args.smoke and args.experiment != "inversebench":
        parser.error("--smoke is only for inversebench")
    if args.experiment == "inversebench":
        if not args.checkpoint.is_file():
            parser.error(f"Checkpoint not found: {args.checkpoint}")
        os.environ["ABR_CHECKPOINT"] = str(args.checkpoint.resolve())
        if args.device:
            os.environ["ABR_DEVICE"] = args.device
    elif args.data_root:
        if not args.data_root.is_dir():
            parser.error(f"Dataset directory not found: {args.data_root}")
        os.environ["ABR_DATA_ROOT"] = str(args.data_root.resolve())
    elif not os.environ.get("ABR_DATA_ROOT"):
        parser.error("Provide --data-root for the real EEG notebooks.")

    source, results = RUNS[args.experiment]
    nb = nbformat.read(ROOT / source, as_version=4)
    if args.smoke:
        stop = next(i for i, c in enumerate(nb.cells)
                    if c.cell_type == "markdown" and c.source.startswith("## 6."))
        nb.cells = nb.cells[:stop]
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    out_dir = ROOT / results
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / ("smoke.ipynb" if args.smoke else "executed.ipynb")
    client = NotebookClient(nb, timeout=-1, kernel_name=args.kernel,
                            resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    finally:
        # Save progress even if a cell fails; the original notebook is untouched.
        nbformat.write(nb, target)
        print(f"Notebook outputs: {target}")
    print(f"Figures and tables: {out_dir}")


if __name__ == "__main__":
    main()
