# Write $WINDSCAPES_RAW/gba/index.txt, the file list norm_gba.py streams from: one line
# "<repository> <path> <bytes>" per GlobalBuildingAtlas tile file at the revisions norm_gba.py pins.
import os
from huggingface_hub import HfApi
REV = {"GBA.LoD1": "9da24b3a8dce436a7420d5c3589de718d7ba14d6", "GBA.ODbLPolygon": "ddf775455af217f9909593c090a52e67be887e7a"}
out = os.environ.get("WINDSCAPES_RAW", "raw") + "/gba"
os.makedirs(out, exist_ok=True)
lines = []
for repo, rev in REV.items():
    for f in HfApi().list_repo_tree(f"zhu-xlab/{repo}", repo_type="dataset", revision=rev, recursive=True):
        if getattr(f, "size", None) is not None and f.path.endswith((".json", ".geojson")):
            lines.append(f"{repo} {f.path} {f.size}\n")
open(f"{out}/index.txt", "w").writelines(lines)
print(len(lines), "files")
