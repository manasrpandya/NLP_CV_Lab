import json
import xml.etree.ElementTree as et

from lmk.data import here
from lmk.infer import cascade_file


def main():
    cascade = et.parse(cascade_file).getroot().find("cascade")
    assert cascade.findtext("width") == cascade.findtext("height") == "20"
    rects = []
    stages = []
    for feat in cascade.findall("features/_"):
        assert feat.findtext("tilted", "0") == "0"
        rects.append([list(map(float, r.text.split())) for r in feat.findall("rects/_")])
    for stage in cascade.findall("stages/_"):
        trees = []
        for stump in stage.findall("weakClassifiers/_"):
            lo, hi, idx, cut = stump.findtext("internalNodes").split()
            assert (lo, hi) == ("0", "-1")
            trees.append([int(idx), float(cut), *map(float, stump.findtext("leafValues").split())])
        stages.append([float(stage.findtext("stageThreshold")), trees])
    dest = here.parents[1] / "web/public/facial-landmarks/eye-cascade.json"
    blocks = []
    for key, rows in (("rects", rects), ("stages", stages)):
        lines = [json.dumps(row, separators=(",", ":")) for row in rows]
        blocks.append(f'  "{key}": [\n    ' + ",\n    ".join(lines) + "\n  ]")
    dest.write_text("{\n" + ",\n".join(blocks) + "\n}\n")


if __name__ == "__main__":
    main()
