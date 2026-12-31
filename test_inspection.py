import csv
import tempfile
import unittest
from pathlib import Path

from inspection import Result, export_results, list_images


class ReviewTests(unittest.TestCase):
    def test_review_policy(self):
        item = Result("test.jpg", ranks=(("8", .8), ("0", .76), ("6", .4)))
        self.assertEqual(item.status(.75), "候选接近")
        self.assertEqual(item.status(.9), "疑似未知")
        item.truth = "6"
        self.assertEqual(item.status(.9), "误判")
        item.error = "bad image"
        self.assertEqual(item.status(.9), "读取失败")

    def test_export_does_not_change_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "中文样本.jpg"
            p.write_bytes(b"source")
            items = list(list_images([root, p]))
            self.assertEqual(len(items), 1)
            items[0].truth = "5"
            items[0].ranks = (("0", .9), ("5", .7), ("6", .4))
            items.append(Result("bad.jpg", error="broken"))
            output = root / "output"
            export_results(items, output, .75)
            self.assertEqual(p.read_bytes(), b"source")
            copies = list((output / "误判" / "5").glob("*.jpg"))
            self.assertEqual(len(copies), 1)
            self.assertEqual(copies[0].read_bytes(), p.read_bytes())
            with (output / "识别结果.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["候选1"], "0")
            self.assertEqual(rows[1]["备注"], "broken")
            with self.assertRaises(FileExistsError):
                export_results(items, output, .75)
