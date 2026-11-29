import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from veh.data import end, fps, frame_ids, img_path, start, test


def clips(root, out):
    out.mkdir(parents=True, exist_ok=True)
    for seq in test:
        ready = set(frame_ids(root, seq))
        with TemporaryDirectory() as d:
            src = Path(d)
            for i, n in enumerate(range(start, end + 1)):
                if n in ready or i == 0:
                    closest = n if n in ready else min(ready)
                    previous = img_path(root, seq, closest).resolve(strict=True)
                (src / f"{i:04}.jpg").symlink_to(previous)
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(src / "%04d.jpg"),
                    "-vf",
                    "scale=640:-2",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-crf",
                    "25",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out / f"{seq}.mp4"),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(src / "0000.jpg"),
                    "-vf",
                    "scale=320:-2",
                    "-frames:v",
                    "1",
                    str(out / f"{seq}.jpg"),
                ],
                check=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=Path("../../web/public/vehicle-counting"))
    args = cli.parse_args()
    clips(args.root, args.out)
