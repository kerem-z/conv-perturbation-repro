import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


class Normalise(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="work/cifar10")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    train = torchvision.datasets.CIFAR10(a.data, train=True, download=True, transform=T.Compose(
        [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()]))
    test = torchvision.datasets.CIFAR10(a.data, train=False, download=True, transform=T.ToTensor())
    generator = torch.Generator().manual_seed(a.seed)
    train_loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, num_workers=2,
                                               generator=generator, pin_memory=amp)
    test_loader = torch.utils.data.DataLoader(test, batch_size=500, num_workers=2)

    model = nn.Sequential(Normalise(), torchvision.models.resnet18(weights=None, num_classes=10)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    checkpoint = os.path.join(a.out, "checkpoint.pt")
    start = 0
    if os.path.exists(checkpoint):
        ck = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        schedule.load_state_dict(ck["schedule"])
        scaler.load_state_dict(ck["scaler"])
        generator.set_state(ck["generator"])
        start = ck["epoch"]

    for epoch in range(start, a.epochs):
        start_time, rate = time.perf_counter(), schedule.get_last_lr()[0]
        loss_sum = torch.zeros((), device=device)
        hits = torch.zeros((), device=device)
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * len(y)
            hits += (logits.detach().argmax(1) == y).sum()
        schedule.step()
        logits, labels = predict(model, test_loader, device)
        accuracy = (logits.argmax(1) == labels).float().mean().item()
        print(f"epoch {epoch + 1:>3}/{a.epochs}  lr {rate:.4f}  loss {loss_sum.item() / len(train):.3f}  "
              f"train {100 * hits.item() / len(train):.1f}%  test {100 * accuracy:.1f}%  {time.perf_counter() - start_time:.1f} s", flush=True)
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "opt": opt.state_dict(),
                    "schedule": schedule.state_dict(), "scaler": scaler.state_dict(),
                    "generator": generator.get_state()}, checkpoint + ".tmp")
        os.replace(checkpoint + ".tmp", checkpoint)

    logits, labels = predict(model, test_loader, device)
    correct = (logits.argmax(1) == labels).numpy()
    model = model.cpu().eval()
    torch.onnx.export(model, torch.zeros(1, 3, 32, 32), os.path.join(a.out, "resnet18.onnx"),
                      input_names=["input"], output_names=["logits"], opset_version=17, dynamo=False)
    images = [int(i) for i in np.nonzero(correct)[0][:50]]
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"test_accuracy": float(correct.mean()), "images": images}, f, indent=1)
    print("test accuracy", correct.mean(), "first 50 correct test images", images)


if __name__ == "__main__":
    main()
