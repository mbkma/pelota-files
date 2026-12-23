#!/usr/bin/env python3
"""Lists the rallies of the recorded shots, longest first: python3 rallies.py [shot ...]

A rally starts at the event "state PLAY" and ends at "rally_end" (see capture.gd); the number of
hits is the number of shots played in it.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def rallies(path):
    start = None
    for line in open(path):
        match = re.match(r"\s*([\d.]+)\s+(.+?)\s+hits (\d+)", line)
        if not match:
            continue
        time, event, hits = float(match.group(1)), match.group(2), int(match.group(3))
        if event == "state PLAY":
            start = time
        elif event == "rally_end" and start is not None:
            yield start, time, hits
            start = None


def main():
    shots = sys.argv[1:] or [
        os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(HERE, "raw", "*.log")))
    ]
    found = []
    for shot in shots:
        for start, end, hits in rallies(os.path.join(HERE, "raw", shot + ".log")):
            found.append((hits, shot, start, end))
    for hits, shot, start, end in sorted(found, reverse=True):
        print(f"{hits:3d} shots  {end - start:5.1f} s  {shot:14s} {start:7.2f} - {end:7.2f}")


if __name__ == "__main__":
    main()
