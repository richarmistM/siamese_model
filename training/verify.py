from locations import RUN
import torch, numpy as np, csv, json
from networks import EnhancedEmbeddingNet, EnhancedSiameseNet

root = RUN


def load(name):
    return torch.load(root / name, map_location="cpu", weights_only=True)


@torch.inference_mode()
def verify():
    torch.set_num_threads(3)
    checkpoint = load("best.pth")
    index = load("index.pt")
    keep = load("keep.pt")
    model = EnhancedSiameseNet(EnhancedEmbeddingNet(pretrained=False))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().cuda()
    centers = checkpoint["centers"].cuda()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
    x = torch.from_numpy(np.load(root / "images.npy", mmap_mode="c"))[index["n"] :]
    y = index["labels"][index["n"] :]
    preds = []
    for batch in x.split(128):
        inputs = (
            ((batch.cuda().float() / 255 - mean) / std).permute(0, 3, 1, 2).contiguous()
        )
        preds.append((model.get_embedding(inputs) @ centers.T).argmax(1))
    pred = torch.cat(preds).cpu()
    names = index["classes"]
    assert checkpoint["classes"] == names
    mask = torch.zeros_like(y, dtype=torch.bool)
    mask[keep] = True
    result = dict(
        epoch=checkpoint["epoch"],
        correct=int((pred == y).sum()),
        total=len(y),
        filtered_correct=int((pred[keep] == y[keep]).sum()),
        filtered_total=len(keep),
    )
    print(result)
    (root / "fp32.json").write_text(json.dumps(result, indent=2))
    with open(root / "fp32_errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "actual", "predicted"])
        for i in ((pred != y) & mask).nonzero().flatten().tolist():
            w.writerow([index["paths"][index["n"] + i], names[y[i]], names[pred[i]]])


verify()
