from collections import Counter
import json
from pathlib import Path


LABEL_DIR = Path("data/ChimpACT_release_v1/labels")

action_counts = Counter()

for json_path in LABEL_DIR.rglob("*.json"):
    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    for annotation in data.get("annotations", []):
        action_counts.update(annotation.get("behaviors", []))


print("Raw action ID value counts:")
for action_id, count in sorted(action_counts.items()):
    print(f"{action_id}: {count}")