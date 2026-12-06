"""Selection metrics for LTD Appendix B.2: accuracy on Df, overall retain accuracy
on Dr, and retain accuracy on the affected (forgotten) class. Clean (untransformed)
CIFAR-100 train images. Writes sel_metrics.json next to the model."""
import argparse, json, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from cifar.src.datasets import build_cifar_dataset
from cifar.methods.dataloaders import split_indices_by_forget_class
from cifar.src.models.backbones import get_model

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--class-to-forget", type=int, default=25)
p.add_argument("--fraction", type=float, default=0.5)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ds = build_cifar_dataset("cifar100", train=True, do_transforms=False)
f_idx, r_idx = split_indices_by_forget_class(ds, a.class_to_forget, a.fraction)
targets = torch.as_tensor(ds.targets)
r_aff = [i for i in r_idx if int(targets[i]) == a.class_to_forget]
m = get_model("cifar100", model_path=a.model, device=dev).eval()

@torch.no_grad()
def acc(idx):
    dl = DataLoader(Subset(ds, idx), batch_size=1000, num_workers=4)
    c = n = 0
    for x, y in dl:
        c += (m(x.to(dev)).argmax(1).cpu() == y).sum().item(); n += len(y)
    return c / n

out = {"forget_acc": acc(f_idx), "retain_acc": acc(r_idx), "retain_affected_acc": acc(r_aff),
       "n_forget": len(f_idx), "n_retain": len(r_idx), "n_retain_affected": len(r_aff)}
Path(a.model).with_name("sel_metrics.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out))
