import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from torchvision.transforms import ToTensor

from datasets import StatusDataset, SiameseStatusDataset, TripletStatusDataset


class PipelineTest(unittest.TestCase):
    def test_zip_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'images'
            archive = Path(tmp) / 'images.zip'
            with ZipFile(archive, 'w') as z:
                for label in ['k', '10-open']:
                    (root / label).mkdir(parents=True)
                    for i, name in enumerate(['a', 'a_0', 'b', 'b_1', 'c', 'c_2']):
                        path = root / label / (name + '.png')
                        Image.new('RGB', (4, 4), (i, 0, 0)).save(path)
                        z.write(path, path.relative_to(root.parent))

            for source in [root, archive]:
                train = StatusDataset(source, ToTensor())
                val = StatusDataset(source, ToTensor(), mode='val', max_samples_per_class=2)
                self.assertEqual(train.classes, ['10-open', 'k'])
                self.assertEqual(len(train) + len(val), 12)
                def groups(dataset):
                    return {(Path(p).parent.name, Path(p).stem.split('_')[0])
                            for p in dataset.img_paths}
                self.assertTrue(groups(train).isdisjoint(groups(val)))
                for cls in [SiameseStatusDataset, TripletStatusDataset]:
                    pairs = cls(val)
                    for i in range(len(val)):
                        images, target = pairs[i]
                        repeated, other = pairs[i]
                        self.assertEqual(target, other)
                        self.assertTrue(all(a.equal(b) for a, b in zip(images, repeated)))
                val.close()


if __name__ == '__main__':
    unittest.main()
