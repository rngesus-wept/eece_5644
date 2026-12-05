"""Build the SemEval-2018 Task 1 E-c dataset as .arrow files.

The dataset's terms of use say "Do not redistribute the data", so the data is
not committed to git. Each teammate runs this once instead:

    python prepare_data.py                 # downloads the official zip (~6 MB)
    python prepare_data.py --zip path.zip  # or use a zip you already have

Output (same layout and columns as sem_eval_2018_task_1.py + save_to_disk):

    semeval2018_task1/subtask5.english/
        dataset_dict.json
        train/       6,838 tweets
        validation/    886 tweets
        test/        3,259 tweets

Columns: ID (str), Tweet (str), and 11 bool emotion columns.
"""

import argparse
import hashlib
import os
import urllib.request
import zipfile

from datasets import Dataset, DatasetDict, Features, Value

URL = "https://saifmohammad.com/WebDocs/AIT-2018/AIT2018-DATA/SemEval2018-Task1-all-data.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
LANGS = {"En": "English", "Es": "Spanish", "Ar": "Arabic"}
EMOTIONS = [
    "anger", "anticipation", "disgust", "fear", "joy", "love",
    "optimism", "pessimism", "sadness", "surprise", "trust",
]
# Original file suffix -> Hugging Face split name.
SPLITS = {"train": "train", "dev": "validation", "test-gold": "test"}

# SHA-256 of the official E-c files. If a download differs in any byte (mirror
# changed, corrupt file, edited copy) the script stops, so every teammate ends up
# with exactly the same train / validation / test tweets.
EXPECTED_SHA256 = {
    ("En", "train"): "9e470a60b4dad2f7f3ac1591b582e0ab48af19990d0af0354d2e89501526d57d",
    ("En", "dev"): "bcb192bd4df68cf440dff7c4ceb8873be964e9c71d01a669c2f329506dbd5d95",
    ("En", "test-gold"): "e7e6b5188015173d87b3ab5f6e3217ac0b8eea558ffbd8d6f2ef99795b6863db",
    ("Es", "train"): "313fd8cabde01cd74db8ee530a50cf16f61f9118e08102796522b3c5d9aff7fb",
    ("Es", "dev"): "b3e94b9019fe5223928125dc9885a428d2ae912f369134da4730642fdb89f12d",
    ("Es", "test-gold"): "cb2a30e4304da3eccfe667312d80970c8ed8c17729ffd6853c5ffc5eb412481a",
    ("Ar", "train"): "c82f0509223287e086b4da7a314277b5d75f53aa94b742114fc85ce6292b4d3a",
    ("Ar", "dev"): "f53187b1594830a6c8bc0fe479c64c99f3f79b7dda868df7f60efa62916ca302",
    ("Ar", "test-gold"): "33321757c511b3349555c84f88be6ce272bd174e6cca7446826f5d72d740ee48",
}
EXPECTED_ROWS = {"En": {"train": 6838, "validation": 886, "test": 3259}}

FEATURES = Features(
    {"ID": Value("string"), "Tweet": Value("string"), **{e: Value("bool") for e in EMOTIONS}}
)


def read_split(zf, lang, suffix):
    member = f"SemEval2018-Task1-all-data/{LANGS[lang]}/E-c/2018-E-c-{lang}-{suffix}.txt"
    rows = {name: [] for name in FEATURES}
    raw = zf.read(member)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256[(lang, suffix)]:
        raise SystemExit(
            f"{member} does not match the official file (sha256 {digest}).\n"
            "Get the original zip from https://competitions.codalab.org/competitions/17751 "
            "or from a teammate and pass it with --zip."
        )
    lines = raw.decode("utf-8").splitlines()
    header = lines[0].split("\t")
    assert header[2:] == EMOTIONS, f"Unexpected columns in {member}: {header}"
    for line in lines[1:]:
        fields = line.split("\t")
        rows["ID"].append(fields[0])
        rows["Tweet"].append(fields[1])
        for emo, value in zip(EMOTIONS, fields[2:]):
            rows[emo].append(bool(int(value)))
    return Dataset.from_dict(rows, features=FEATURES)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zip", help="Path to SemEval2018-Task1-all-data.zip (downloaded if omitted)")
    parser.add_argument("--lang", default="En", choices=LANGS, help="Language (default: En)")
    parser.add_argument("--out", help="Output folder (default: semeval2018_task1/subtask5.<language>)")
    args = parser.parse_args()

    zip_path = args.zip
    if zip_path is None:
        zip_path = os.path.join(HERE, "semeval2018_task1", "SemEval2018-Task1-all-data.zip")
        if not os.path.exists(zip_path):
            os.makedirs(os.path.dirname(zip_path), exist_ok=True)
            print(f"Downloading {URL}")
            # saifmohammad.com answers both the default Python-urllib
            # User-Agent and a bare "Mozilla/5.0" with 406; send a realistic
            # browser-like one.
            req = urllib.request.Request(
                URL,
                headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                },
            )
            with urllib.request.urlopen(req, timeout=120) as r, open(zip_path, "wb") as f:
                f.write(r.read())

    out = args.out or os.path.join(HERE, "semeval2018_task1", f"subtask5.{LANGS[args.lang].lower()}")
    with zipfile.ZipFile(zip_path) as zf:
        ds = DatasetDict({hf: read_split(zf, args.lang, suffix) for suffix, hf in SPLITS.items()})
    for name, n in EXPECTED_ROWS.get(args.lang, {}).items():
        assert ds[name].num_rows == n, f"{name}: {ds[name].num_rows} rows, expected {n}"
    ds.save_to_disk(out)

    for name, split in ds.items():
        print(f"{name:<11}{split.num_rows:>6} tweets")
    print(f"Checksums OK. Saved to {out}")


if __name__ == "__main__":
    main()
