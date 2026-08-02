"""One-time downloader for a couple of short SoccerNet-tracking clips.

This is setup tooling, not a runtime dependency of the library -- install the
`SoccerNet` pip package yourself before running this, rather than adding it to
pitch-control's own `cv` dependency group:

    uv run --with SoccerNet python examples/download_soccernet_clips.py

Per https://www.soccer-net.org/data (checked 2026-08-02): only the raw
full-match broadcast video files require the NDA form. The `tracking` task
used here (extracted frame images + ground-truth tracks, not full broadcast
video) is listed as open access -- no signup needed. ``--password`` is kept as
an option in case that policy changes or a different task is substituted;
leave it unset for the open-access `tracking` task. Re-check the `SoccerNet`
package's README for the current download API if this stops working -- this
script reflects the API as of early 2026.

Usage::

    python examples/download_soccernet_clips.py --out data/soccernet

Downloads only the `test` split by default -- a handful of ~30s clips, not the
full dataset. Pass --split train test challenge to widen this.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", default="data/soccernet", help="local download directory"
    )
    parser.add_argument(
        "--password",
        default=None,
        help="SoccerNet NDA password, if your account needs one",
    )
    parser.add_argument(
        "--split",
        nargs="+",
        default=["test"],
        help="which split(s) to fetch (train/test/challenge)",
    )
    args = parser.parse_args()

    from SoccerNet.Downloader import SoccerNetDownloader

    downloader = SoccerNetDownloader(LocalDirectory=args.out)
    if args.password:
        downloader.password = args.password

    print(f"Downloading SoccerNet 'tracking' task, split(s)={args.split} -> {args.out}")
    downloader.downloadDataTask(task="tracking", split=args.split)
    print("Done. Clips + ground-truth tracks are under", args.out)


if __name__ == "__main__":
    main()
