from locations import RUN, SOURCE
import torch, zipfile, collections

root = RUN
index = torch.load(root / "index.pt", map_location="cpu", weights_only=True)
p, n = index["paths"], index["n"]
with zipfile.ZipFile(SOURCE) as z:

    def key(path):
        info = z.getinfo(path)
        return info.CRC, info.file_size

    train = collections.defaultdict(list)
    for path in p[:n]:
        train[key(path)].append(path)
    duplicates = [
        i
        for i, path in enumerate(p[n:])
        if any(z.read(path) == z.read(t) for t in train.get(key(path), []))
    ]
    print("identical files in validation:", len(duplicates))
    (root / "duplicates.txt").write_text("\n".join(map(str, duplicates)))
