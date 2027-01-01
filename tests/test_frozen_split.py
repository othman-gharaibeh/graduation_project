import json
import unittest
from pathlib import Path


class FrozenSplitTests(unittest.TestCase):
    def test_manifest_splits_do_not_overlap_by_hash(self):
        manifest_path = Path("data/flower_photos_split_manifest.json")
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        seen = {}
        for item in manifest["images"]:
            previous = seen.get(item["sha256"])
            if previous is not None:
                self.assertEqual(
                    previous,
                    item["split"],
                    f"Hash appears in multiple splits: {item['sha256']}",
                )
            seen[item["sha256"]] = item["split"]

        split_counts = {
            split: sum(
                item["split"] == split
                for item in manifest["images"]
            )
            for split in ("training", "validation", "frozen_test")
        }
        self.assertGreater(split_counts["training"], 0)
        self.assertGreater(split_counts["validation"], 0)
        self.assertGreater(split_counts["frozen_test"], 0)
        self.assertAlmostEqual(
            split_counts["training"] / len(manifest["images"]),
            0.70,
            delta=0.05,
        )
        self.assertAlmostEqual(
            split_counts["frozen_test"] / len(manifest["images"]),
            0.20,
            delta=0.05,
        )


if __name__ == "__main__":
    unittest.main()
