import hashlib
import random
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

wi_url = "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz"
wi_hash = "d5cbf68cda3da0c3af69dd672614d07287bfe996b87da0c75051d5349d76c666"
jfleg_rev = "ee06ff806a208aba815ac45313f4e750a48330a5"
ignored = {"noop", "UNK", "Um"}


@dataclass
class Row:
    words: list[str]
    edits: dict

    @property
    def source(self):
        return detok(self.words)

    def target(self, annotator=0):
        words = self.words.copy()
        for start, end, _, replacement in reversed(self.edits.get(annotator, [])):
            words[start:end] = replacement.split()
        return detok(words)

    def labels(self):
        labels = [0] * len(self.words)
        for start, end, _, _ in self.edits.get(0, []):
            if start == end:
                start = min(start, len(labels) - 1)
                end = start + 1
            labels[start:end] = [1] * (end - start)
        return labels


def detok(words):
    text = " ".join(words)
    text = re.sub(r" (?=[,.;:!?%\)\]\}])|(?<=[\(\[\{]) ", "", text)
    text = re.sub(r" (n['’]t|['’](?:s|m|d|re|ve|ll))\b", r"\1", text, flags=re.I)
    text = re.sub(r'(["“]) (.*?) (["”])', r"\1\2\3", text)
    return re.sub(r"([$£€]) (?=\d)", r"\1", text)


def parse_m2(text):
    if not text.strip():
        return
    for block in re.split(r"\n\s*\n", text.strip()):
        src, *lines = block.splitlines()
        if not src.startswith("S "):
            continue
        words = src[2:].split()
        if not words:
            continue
        annotations = {}
        for line in lines:
            if not line.startswith("A "):
                continue
            span, kind, fix, _, _, annotator = line[2:].split("|||")
            start, end = map(int, span.split())
            edits = annotations.setdefault(int(annotator), [])
            if start >= 0 and kind not in ignored:
                edits.append((start, end, kind, fix))
        yield Row(words, {n: sorted(edits, key=lambda e: e[:2]) for n, edits in annotations.items()})


def rows(path):
    return list(parse_m2(Path(path).read_text(encoding="utf-8")))


def files(root=Path("data")):
    root.mkdir(parents=True, exist_ok=True)
    prefix = "wi+locness/m2"
    train = root / prefix / "ABC.train.gold.bea19.m2"
    test = root / prefix / "ABCN.dev.gold.bea19.m2"
    if not (train.exists() and test.exists()):
        archive = root / "wi.tar.gz"
        if not archive.exists():
            urlretrieve(wi_url, archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != wi_hash:
            raise ValueError("W&I+LOCNESS archive checksum mismatch")
        with tarfile.open(archive) as tar:
            tar.extractall(
                root, members=[tar.getmember(str(p.relative_to(root))) for p in (train, test)], filter="data"
            )
    return train, test


def train_val(path, n=0, seed=5, val_n=1200):
    data = rows(path)
    random.Random(seed).shuffle(data)
    val = data[:val_n]
    val_sources = {r.source.casefold() for r in val}
    train = [r for r in data[val_n:] if r.source.casefold() not in val_sources]
    return train[: n or None], val


def jfleg(root=Path("data")):
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "jfleg"
    base = f"https://raw.githubusercontent.com/keisks/jfleg/{jfleg_rev}"
    suffixes = ["test.src", *(f"test.ref{i}" for i in range(4))]
    paths = []
    for name in ["eval/gleu.py", *(f"test/{s}" for s in suffixes)]:
        path = folder / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(f"{base}/{name}", path)
        paths.append(path)
    return paths[0], paths[1], paths[2:]


if __name__ == "__main__":
    print([(str(p), len(rows(p))) for p in files()])
    print(jfleg())
