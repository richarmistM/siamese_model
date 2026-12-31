from locations import RUN, SOURCE
import numpy as np, torch, time, zipfile, io
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from datasets import StatusDataset, image_index

out = RUN
source = SOURCE
if not source.is_file():
    raise FileNotFoundError(source)
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    raise FileExistsError(f"请使用新的空目录，避免覆盖现有结果: {out}")
index = image_index(source)
train, val = [StatusDataset(source, mode=m, index=index) for m in ("train", "val")]
assert not set(train.img_paths).intersection(val.img_paths)
paths = train.img_paths + val.img_paths
print(len(train), len(val), len(paths), train.classes)
pixels = np.lib.format.open_memmap(
    out / "images.npy", "w+", dtype=np.uint8, shape=(len(paths), 96, 96, 3)
)


def decode(item):
    i, data = item
    with Image.open(io.BytesIO(data)) as im:
        pixels[i] = np.asarray(
            im.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
        )


start = time.time()
with zipfile.ZipFile(source) as archive, ThreadPoolExecutor(6) as pool:
    for a in range(0, len(paths), 4096):
        list(
            pool.map(
                decode,
                (
                    (i, archive.read(paths[i]))
                    for i in range(a, min(a + 4096, len(paths)))
                ),
            )
        )
        if a % 16384 == 0:
            print(a, round(time.time() - start, 1))
pixels.flush()
torch.save(
    dict(
        classes=train.classes,
        n=len(train),
        labels=torch.tensor(train.labels + val.labels),
        paths=paths,
    ),
    out / "index.pt",
)
print("ready", time.time() - start)
