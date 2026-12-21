"""Authorized public retrieval and read-only external export inventory."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

FILES = {
    33076496: "tblASVsamples.csv",
    26770931: "tblhctmeta.csv",
    26770997: "tblASVtaxonomy_silva132_v4v5_filter.csv",
    26393788: "tblcounts_asv_melt.csv",
}
ARTICLES = {33076496: 12016983, 26770931: 12016986, 26770997: 12016992, 26393788: 12016989}
SIZES = {33076496: 884086, 26770931: 83790, 26770997: 9305499, 26393788: 17898355}


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(destination):
    destination.mkdir(mode=0o700)
    manifest = {}
    for file_id, name in FILES.items():
        url = f"https://api.figshare.com/v2/file/download/{file_id}"
        path = destination / name
        with urlopen(url, timeout=120) as source, path.open("xb") as output:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
        if path.stat().st_size != SIZES[file_id]:
            raise ValueError(f"Unexpected Figshare response length for {name}")
        manifest[name] = {"file_id": file_id, "article_id": ARTICLES[file_id], "sha256": sha256(path)}
    write_json(destination / "SHA256SUMS.json", manifest)


# SHA-256 of the files retrieved on 2026-11-24 (MD5 matched figshare); see the data manifest.
PINNED = {
    33076496: "e4419328a5ee28724d78c1f9934baa87bdc66985126ac5f33f63a0f11137bf7a",
    26770931: "3e5fe331ca1f824aca8258c0a848292937e3caa1042d8227eefc5599b051ab18",
    26393788: "f0da0ba412c80d4532a74b82b08ae342717887daff3ada0d80b26f11267a37e4",
    26770997: "80e6739e6bdb55bcaa363216392e8f7b1043f5c2c18f9c82baf878893ecfdca1",
}


def verify(destination):
    for file_id, name in FILES.items():
        if sha256(destination / name) != PINNED[file_id]:
            raise ValueError(f"Pinned checksum mismatch: {name}")


def inventory(root):
    return {
        "metadata_present": (root / "metadata.tsv").is_file(),
        "species_tables": sum(path.is_file() for path in (root / "species").glob("*.tsv.gz")),
        "interpretation": "File presence only; accession coverage and cMD 3.21.8 provenance require verification.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "download"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if args.mode == "inventory":
        print(json.dumps(inventory(args.path)))
    elif args.authorized:
        download(args.path)
    else:
        parser.error("Figshare retrieval requires authorization")


if __name__ == "__main__":
    main()
