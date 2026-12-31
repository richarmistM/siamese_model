from locations import RUN
import time, csv, os, json
import numpy as np
import torch
from torch.nn import functional as F
from networks import EnhancedEmbeddingNet, EnhancedSiameseNet

root = RUN
if any((root / name).exists() for name in ("best.pth", "last.pth", "metrics.jsonl")):
    raise FileExistsError(f"目标目录已有训练结果: {root}")
torch.manual_seed(42)
torch.set_num_threads(3)
device = "cuda"
print(torch.cuda.get_device_name(), torch.__version__)
data = torch.load(root / "index.pt", weights_only=True)
n, classes = data["n"], data["classes"]
k = len(classes)
y = data["labels"].cuda()
images = torch.from_numpy(np.load(root / "images.npy", mmap_mode="c"))
model = EnhancedSiameseNet(EnhancedEmbeddingNet()).to(
    device, memory_format=torch.channels_last
)
net = model.embedding_net
head = torch.nn.Linear(128, k, bias=False).cuda()
epochs = 6
bs = 128
opt = torch.optim.AdamW(
    [
        {"params": net.parameters(), "lr": 0.0002},
        {"params": head.parameters(), "lr": 0.002},
    ],
    weight_decay=1e-4,
    fused=True,
)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-6)
mean = torch.tensor([0.485, 0.456, 0.406], device=device)
std = torch.tensor([0.229, 0.224, 0.225], device=device)


def embed(ids, train=False):
    x = images[ids].to(device, non_blocking=True).float() / 255
    if train:
        # Mild exposure and colour variation, preserving the orientation of glyphs.
        x = (
            x * torch.empty((len(x), 1, 1, 1), device=device).uniform_(0.8, 1.2)
            + torch.empty((len(x), 1, 1, 3), device=device).uniform_(-0.04, 0.04)
        ).clamp_(0, 1)
    x = ((x - mean) / std).permute(0, 3, 1, 2)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(x).float()


def objective(z, t):
    # Shared embeddings for all pairs in the batch, equal weight for positives and negatives.
    d = (2 - 2 * z @ z.T).clamp_min(1e-7)
    same = t[:, None] == t
    pos = same.fill_diagonal_(False)
    neg = t[:, None] != t
    pair = 0.25 * (
        (d * pos).sum() / pos.sum().clamp_min(1)
        + ((1 - d.sqrt()).relu().square() * neg).sum() / neg.sum().clamp_min(1)
    )
    return pair + F.cross_entropy(16 * z @ F.normalize(head.weight).T, t)


@torch.no_grad()
def evaluate():
    model.eval()
    z = torch.cat([embed(slice(i, min(i + bs, len(y)))) for i in range(0, len(y), bs)])
    centers = F.normalize(F.one_hot(y[:n], k).float().T @ z[:n])
    pred = (z[n:] @ centers.T).argmax(1)
    cm = torch.bincount(y[n:] * k + pred, minlength=k * k).view(k, k).cpu()
    return centers.cpu(), cm, pred.cpu()


best = -1
start = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    loss_sum = torch.zeros((), device=device)
    seen = 0
    for i, ids in enumerate(torch.randperm(n).split(bs)):
        opt.zero_grad(set_to_none=True)
        loss = objective(embed(ids, True), y[ids.cuda()])
        loss.backward()
        opt.step()
        loss_sum += loss.detach() * len(ids)
        seen += len(ids)
        if i % 200 == 0:
            print(
                epoch,
                seen,
                round(loss_sum.item() / seen, 5),
                round(time.time() - start, 1),
                "sec",
                round(torch.cuda.max_memory_allocated() / 2**20),
                "MiB",
            )
    assert seen == n and torch.isfinite(loss_sum)
    sched.step()
    print("validating", epoch, seen)
    centers, cm, pred = evaluate()
    correct = cm.diag().sum().item()
    acc = correct / len(pred)
    macro = (cm.diag().double() / cm.sum(1)).mean().item()
    row = dict(
        epoch=epoch,
        trained=seen,
        loss=loss_sum.item() / n,
        correct=correct,
        total=len(pred),
        accuracy=acc,
        macro_recall=macro,
        elapsed_s=round(time.time() - start, 2),
    )
    print(row)
    with open(root / "metrics.jsonl", "a") as f:
        print(json.dumps(row), file=f)
    if acc > best:
        best = acc
        torch.save(
            dict(
                model_state_dict=model.state_dict(),
                classes=classes,
                centers=centers,
                input_size=96,
                **row,
            ),
            root / "best.tmp",
        )
        os.replace(root / "best.tmp", root / "best.pth")
        with open(root / "confusion.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["actual/predicted"] + classes)
            for name, line in zip(classes, cm.tolist()):
                w.writerow([name] + line)
        with open(root / "errors.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["file", "actual", "predicted"])
            for p, a, b in zip(
                data["paths"][n:], data["labels"][n:].tolist(), pred.tolist()
            ):
                if a != b:
                    w.writerow([p, classes[a], classes[b]])
    torch.save(
        dict(
            model_state_dict=model.state_dict(),
            head=head.state_dict(),
            optimizer_state_dict=opt.state_dict(),
            scheduler_state_dict=sched.state_dict(),
            classes=classes,
            centers=centers,
            input_size=96,
            **row,
        ),
        root / "last.tmp",
    )
    os.replace(root / "last.tmp", root / "last.pth")
print("complete", best)
