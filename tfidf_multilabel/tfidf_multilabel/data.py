"""Loading the team's SemEval-2018 E-c splits and checking them.

The data itself comes only from the team module semeval_data.py (in the team
repository), so every model in the project sees the same splits, the same
emotion order and the same metrics. Nothing here downloads or writes the data.
"""
import importlib.util
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("train", "validation", "test")


@dataclass
class Split:
    ids: np.ndarray
    text: np.ndarray
    Y: np.ndarray  # (n, 11) int 0/1, columns in the team's EMOTIONS order

    def __len__(self):
        return len(self.text)

    def take(self, idx):
        return Split(self.ids[idx], self.text[idx], self.Y[idx])


def default_team_repo():
    """$EECE5644_TEAM_REPO, else the folder above this project if it holds
    semeval_data.py (this project inside the team repo), else ../team_repo."""
    here = Path(__file__).resolve().parents[1]
    if os.environ.get("EECE5644_TEAM_REPO"):
        return os.environ["EECE5644_TEAM_REPO"]
    if (here.parent / "semeval_data.py").is_file():
        return str(here.parent)
    return str(here.parent / "team_repo")


def import_team_module(team_repo):
    """Import semeval_data.py from the team repository folder."""
    path = Path(team_repo) / "semeval_data.py"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Pass --team-repo or set EECE5644_TEAM_REPO.")
    spec = importlib.util.spec_from_file_location("semeval_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_team_splits(team):
    """{split: Split} built with the team module, keeping the tweet IDs."""
    ds = team.load_dataset_dict()
    splits = {}
    for name in SPLITS:
        frame = ds[name].to_pandas()
        splits[name] = Split(frame["ID"].to_numpy(dtype=object), frame["Tweet"].to_numpy(dtype=object),
                             frame[team.EMOTIONS].astype(int).to_numpy())
    # The same texts and labels the team's load_splits() gives, in the same order.
    reference = team.load_splits()
    for name in SPLITS:
        texts, Y = reference[name]
        assert list(splits[name].text) == list(texts) and (splits[name].Y == Y).all(), name
    return splits


_URL = re.compile(r"https?://\S+|www\.\S+")
_USER = re.compile(r"@\w+")


def normalise(text):
    """Lower case, URLs and @mentions replaced, whitespace collapsed."""
    text = _USER.sub("@user", _URL.sub("http", str(text).lower()))
    return " ".join(text.split())


def check(splits, emotions):
    """Row counts, label balance, empty text and duplicates within and across splits."""
    report = {"rows": {}, "neutral": {}, "mean_emotions_per_tweet": {}, "emotion_share": {},
              "missing_or_empty_text": {}, "missing_ids": {}, "duplicate_ids_within": {},
              "duplicate_text_within": {}, "duplicate_text_within_normalised": {},
              "conflicting_labels_within_normalised": {}}
    for name, part in splits.items():
        text = [t if isinstance(t, str) else "" for t in part.text]
        report["rows"][name] = len(part)
        report["neutral"][name] = int((part.Y.sum(axis=1) == 0).sum())
        report["mean_emotions_per_tweet"][name] = round(float(part.Y.sum(axis=1).mean()), 3)
        report["emotion_share"][name] = {e: round(float(v), 4) for e, v in zip(emotions, part.Y.mean(axis=0))}
        report["missing_or_empty_text"][name] = int(sum(1 for t in text if not t.strip()))
        report["missing_ids"][name] = int(sum(1 for i in part.ids if i is None or str(i).strip() == ""))
        report["duplicate_ids_within"][name] = int(len(part.ids) - len(set(part.ids)))
        report["duplicate_text_within"][name] = int(len(text) - len(set(text)))
        groups = {}
        for t, y in zip(text, part.Y):
            groups.setdefault(normalise(t), set()).add(tuple(int(v) for v in y))
        report["duplicate_text_within_normalised"][name] = int(len(text) - len(groups))
        report["conflicting_labels_within_normalised"][name] = int(sum(len(v) > 1 for v in groups.values()))
    across = {}
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            na = {normalise(t) for t in splits[a].text}
            nb = {normalise(t) for t in splits[b].text}
            across[f"{a}/{b}"] = {"same_id": len(set(splits[a].ids) & set(splits[b].ids)),
                                  "same_text": len(set(splits[a].text) & set(splits[b].text)),
                                  "same_text_normalised": len(na & nb)}
    report["overlap_across_splits"] = across
    return report
