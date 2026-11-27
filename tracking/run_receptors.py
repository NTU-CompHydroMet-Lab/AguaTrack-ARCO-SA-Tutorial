"""Rerun the AguaTrack-ARCO-SA tracking with WAM2layers v3, one receptor cell at a time, on CPU.

In the dataset, every receptor cell is tagged on its own. This script does the same with plain
WAM2layers: for each cell of receptors.csv it writes a configuration whose tagging_region is that
cell, with every other setting taken from config.yaml, and runs `wam2layers track` on one CPU core.
Several cells can run at the same time (--jobs). The ERA5 input must be preprocessed once
beforehand (README.md).

Output, for receptor cell N, in {output_folder}/receptor_N/:
    config.yaml   the configuration of the run
    track.log     the console output of WAM2layers
    daily/        backtrack_YYYY-MM-DDT00-00.nc, one file per day with e_track, losses, gains
                  and tagged_precip on the 301 x 261 grid of the dataset, in kg m-2 per day
A cell whose run has finished is skipped, so the script can be stopped and started again.

Examples:
    python run_receptors.py --receptors 6050 17283 --jobs 2     # Manaus and one La Plata cell
    python run_receptors.py --all --jobs 48                      # every receptor cell
"""
import argparse
import csv
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
# Half the side of the tagging box, in degrees. It is smaller than half the 0.25 deg grid spacing,
# so the box holds exactly one grid point: the receptor cell.
HALF_CELL = 0.1
SINGLE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                         "NUMEXPR_NUM_THREADS")}
PATH_KEYS = ("preprocessed_data_folder", "output_folder")


def read_receptors(path: Path) -> dict[int, tuple[float, float]]:
    """tagging_mask index -> (latitude, longitude) of the receptor cell."""
    with open(path) as f:
        return {int(row["tagging_mask"]): (float(row["tag_lat"]), float(row["tag_lon"]))
                for row in csv.DictReader(f)}


def receptor_config(base: dict, base_dir: Path, index: int, lat: float, lon: float) -> tuple[dict, Path]:
    """Configuration of one receptor cell, with absolute paths, and its output folder."""
    config = dict(base)
    for key in PATH_KEYS:
        config[key] = str((base_dir / base[key]).resolve())
    folder = Path(config["output_folder"]) / f"receptor_{index:05d}"
    config["tagging_region"] = [round(lon - HALF_CELL, 4), round(lat - HALF_CELL, 4),
                                round(lon + HALF_CELL, 4), round(lat + HALF_CELL, 4)]
    config["output_folder"] = str(folder / "daily")
    return config, folder


def run(index: int, config: dict, folder: Path, executable: str) -> tuple[int, str, float]:
    done = folder / "finished"
    if done.exists():
        return index, "skipped, already finished", 0.0
    start = time.time()
    (folder / "daily").mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    with open(folder / "track.log", "w") as log:
        result = subprocess.run([executable, "track", str(path)], stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, **SINGLE_THREAD})
    if result.returncode:
        return index, f"FAILED (exit {result.returncode}), see {folder / 'track.log'}", time.time() - start
    done.touch()
    return index, "finished", time.time() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--list", type=Path, default=HERE / "receptors.csv",
                        help="receptor cells, columns tagging_mask, tag_lat, tag_lon")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--receptors", type=int, nargs="+", help="tagging_mask indices of the cells to run")
    which.add_argument("--all", action="store_true", help="run every cell of the list")
    parser.add_argument("--jobs", type=int, default=1, help="cells run at the same time, one CPU core each")
    parser.add_argument("--wam2layers", default="wam2layers", help="the wam2layers command")
    args = parser.parse_args()

    base = yaml.safe_load(args.config.read_text())
    cells = read_receptors(args.list)
    todo = sorted(cells) if args.all else args.receptors
    unknown = [i for i in todo if i not in cells]
    if unknown:
        raise SystemExit(f"not in {args.list}: {unknown}")
    print(f"{len(todo)} receptor cells, {args.jobs} at a time", flush=True)

    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:   # each thread only waits for its wam2layers
        futures = []
        for index in todo:
            config, folder = receptor_config(base, args.config.parent.resolve(), index, *cells[index])
            futures.append(pool.submit(run, index, config, folder, args.wam2layers))
        for future in as_completed(futures):
            index, status, seconds = future.result()
            if status.startswith("FAILED"):
                failed.append(index)
            print(f"receptor {index:05d}: {status}" + (f" in {seconds / 60:.1f} min" if seconds else ""),
                  flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} cells failed: {sorted(failed)}")


if __name__ == "__main__":
    main()
