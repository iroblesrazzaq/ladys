"""Refresh public recording metadata for review. No recordings are downloaded."""

import argparse
import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

BWB = (
    "https://raw.githubusercontent.com/brainbench-org/ibl-bwb/"
    "a60f41fbeb192dc17690fa475884bb4b40790d86/ibl_brain_wide_bench_2026/data/"
)
BWM = (
    "https://raw.githubusercontent.com/int-brain-lab/paper-brain-wide-map/"
    "118fc36cb3602934466ad2c6087c2b3b441f9f1f/brainwidemap/fixtures/2023_12_bwm_release.csv"
)
ALLEN = "visual-coding-neuropixels/ecephys-cache/"
IBL = "brainsets/selected_units/ibl_brain_wide_bench_2026/"


def read(url):
    with urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def inventory(bucket, prefix):
    xml = ET.fromstring(
        read(f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}")
    )
    if xml.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete S3 listing. Check pagination before updating.")
    return {
        obj.findtext("{*}Key"): (
            obj.findtext("{*}Size"),
            obj.findtext("{*}ETag").strip('"'),
        )
        for obj in xml.findall("{*}Contents")
    }


def allen():
    bucket = "allen-brain-observatory"
    objects = inventory(bucket, ALLEN)
    table = read(f"https://{bucket}.s3.amazonaws.com/{ALLEN}sessions.csv")
    for row in csv.DictReader(table.splitlines()):
        if row["has_nwb"] == "True":
            sid = row["id"]
            key = f"{ALLEN}session_{sid}/session_{sid}.nwb"
            yield (
                sid,
                row["specimen_id"],
                row["date_of_acquisition"][:10],
                row["session_type"],
                "",
                "Allen_VCN",
                bucket,
                key,
                *objects[key],
            )


def ibl():
    bucket = "brain-wide-bench"
    objects = inventory(bucket, IBL)
    sessions = {}
    for row in csv.DictReader(read(BWM).splitlines()):
        identity = row["subject"], row["date"]
        if sessions.setdefault(row["eid"], identity) != identity:
            raise ValueError(f"Conflicting metadata for {row['eid']}")
    for group in ("pretrain", "eval"):
        for sid in read(BWB + group + "_eids.txt").split():
            key = f"{IBL}{group}/{sid}.h5"
            yield (
                sid,
                *sessions[sid],
                "",
                group,
                "IBL_BWB",
                bucket,
                key,
                *objects[key],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for candidate CSVs")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("allen_vcn", sorted(allen())), ("ibl_bwb", sorted(ibl()))):
        if not rows or len({r[0] for r in rows}) != len(rows):
            raise ValueError(f"Empty or duplicate session list for {name}")
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                [
                    "session_id",
                    "subject_id",
                    "recorded_on",
                    "protocol",
                    "source_group",
                    "directory",
                    "bucket",
                    "key",
                    "size",
                    "etag",
                ]
            )
            writer.writerows(rows)


if __name__ == "__main__":
    main()
