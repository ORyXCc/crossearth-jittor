"""Compare synchronized CrossEarth updates and verify the final checkpoints on Vaihingen."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from crossearth_core.experiment import atomic_path, write_json


def read_json(path):
    return json.loads(path.read_text())


def history(folder):
    losses, vals = {}, {}
    path = folder / "metrics.jsonl"
    if path.exists():
        with path.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["event"] == "train":
                    if not math.isfinite(row["loss"]):
                        raise ValueError(f"Non-finite loss in {path}")
                    losses[row["step"]] = row
                elif row["event"] == "val":
                    vals[row["step"]] = row
    return losses, vals


def csv_file(path, header, rows):
    with atomic_path(path) as temp, temp.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def check_val(row, images):
    hist = np.asarray(row["confusion_matrix"], dtype=np.int64)
    if hist.shape != (6, 6) or (hist < 0).any() or hist.sum() != row["valid_pixels"] or row["images"] != images:
        raise ValueError("Invalid validation coverage or confusion matrix")
    union = hist.sum(0) + hist.sum(1) - hist.diagonal()
    value = float((hist.diagonal()[union > 0] / union[union > 0]).mean() * 100)
    if not math.isclose(value, row["mIoU"], abs_tol=1e-7):
        raise ValueError("mIoU differs from confusion matrix")
    return hist.sum(1)


def compare(folder, require_complete=False):
    recipes = [folder / b / "recipe.json" for b in ("jittor","torch")]
    if not all(p.exists() for p in recipes):
        if require_complete:
            raise ValueError("Missing run recipe")
        return {}
    left, right = (read_json(p) for p in recipes)
    for field in ("config", "train_root", "val_root", "val_images", "backbone_sha256", "task_init_sha256"):
        if left[field] != right[field]:
            raise ValueError(f"Paired run settings differ in {field}")
    c = left["config"]["train"]
    end, images = c["max_iters"], left["val_images"]
    if images != left["config"]["val"]["tiles"]:
        raise ValueError("A partial validation cannot be included in the formal comparison")
    jt, jval = history(folder/"jittor")
    pt, pval = history(folder/"torch")
    steps = sorted(jt.keys() & pt.keys())
    loss_rows = []
    for step in steps:
        j, t = jt[step], pt[step]
        if not math.isclose(j["lr"],t["lr"],rel_tol=2e-6,abs_tol=1e-12):
            raise ValueError(f"Learning rates differ at {step}")
        loss_rows.append((step,j["loss"],t["loss"],j["loss"]-t["loss"],j["lr"],t["lr"]))
    csv_file(folder/"loss.csv", ["update","jittor_loss","torch_loss","jittor_minus_torch","jittor_lr","torch_lr"],loss_rows)
    vals = []
    for step in sorted(jval.keys() & pval.keys()):
        j, t = jval[step], pval[step]
        if not np.array_equal(check_val(j,images),check_val(t,images)):
            raise ValueError(f"Different ground-truth histograms at {step}")
        vals.append((step,images,j["mIoU"],t["mIoU"],j["mIoU"]-t["mIoU"]))
    csv_file(folder/"validation.csv",["update","images","jittor_mIoU_pct","torch_mIoU_pct","jittor_minus_torch_pp"],vals)
    last = steps[-1] if steps else 0
    stats = dict(updates={"jittor":max(jt,default=0),"torch":max(pt,default=0)},paired_updates=len(steps),
                 final_step=end,validations=[dict(step=s,images=n,jittor=j,torch=t,difference_pp=d) for s,n,j,t,d in vals],
                 complete=False)
    if steps:
        for window in (50,1000):
            rows=loss_rows[-window:]
            stats[f"last_{window}_paired_loss"] = dict(n=len(rows),jittor=mean(v[1] for v in rows),torch=mean(v[2] for v in rows))
    checks = {b:folder/b/"recheck"/"metrics.json" for b in ("jittor","torch")}
    if end in jval and end in pval and all(v.is_file() for v in checks.values()):
        if set(jt) != set(range(1,end+1)) or set(pt) != set(jt):
            raise ValueError("Missing optimizer updates")
        expected = set(range(c["val_interval"],end+1,c["val_interval"])) | {end}
        if set(jval) != expected or set(pval) != expected:
            raise ValueError("Missing scheduled full validations")
        stats["independent"] = {}
        for backend,file in checks.items():
            recheck = read_json(file)
            logged = (jval if backend=="jittor" else pval)[end]
            if (recheck["step"]!=end or not np.array_equal(check_val(recheck,images),check_val(logged,images))
                    or abs(recheck["mIoU"]-logged["mIoU"])>.01):
                raise ValueError(f"Reloaded {backend} checkpoint disagrees with training validation")
            stats["independent"][backend]=recheck["mIoU"]
        stats["complete"]=True
    if require_complete and not stats["complete"]:
        raise ValueError("The two runs and their independent final evaluations are not complete")
    write_json(folder/"comparison.json",stats)
    status="两个最终检查点已独立复评" if stats["complete"] else "训练或最终复评进行中"
    lines=["# CrossEarth · Potsdam RGB → Vaihingen","",status+"。","",
           f'同一初始化，单卡 batch 1。Jittor 已记录 {stats["updates"]["jittor"]:,} 步，PyTorch 已记录 {stats["updates"]["torch"]:,} 步，计划各 {end:,} 步。',""]
    if steps:
        avg=stats["last_50_paired_loss"]
        lines.extend([f'截至双方共同的第 {last:,} 步，最近 {avg["n"]} 次更新的平均总 loss 为 Jittor {avg["jittor"]:.5f}、PyTorch {avg["torch"]:.5f}。', ""])
    if vals:
        lines.extend(["| 更新步 | 验证图 | Jittor mIoU | PyTorch mIoU | 差值（百分点） |","| ---: | ---: | ---: | ---: | ---: |"])
        lines.extend(f"| {s:,} | {n} | {j:.4f}% | {t:.4f}% | {d:+.4f} |" for s,n,j,t,d in vals)
        lines.append("")
    if stats["complete"]:
        lines.extend([f'第 {end:,} 步重新加载后，Jittor mIoU 为 {stats["independent"]["jittor"]:.4f}%，PyTorch 为 {stats["independent"]["torch"]:.4f}%。', ""])
        plot(folder, loss_rows, vals)
    lines.append("[逐步训练损失](loss.csv) · [完整验证集成绩](validation.csv) · [机器可读核查记录](comparison.json)")
    with atomic_path(folder/"comparison.md") as temp:
        temp.write_text("\n".join(lines)+"\n")
    return stats


def plot(folder, losses, vals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(ax,va)=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    size=min(100,len(losses))
    for key,i in (("Jittor",1),("PyTorch",2)):
        series=np.convolve([r[i] for r in losses],np.ones(size)/size,mode="valid")
        ax.plot([r[0] for r in losses[size-1:]],series,label=key,linewidth=1)
        va.plot([v[0] for v in vals],[v[i+1] for v in vals],marker="o",label=key)
    ax.set(xlabel="Optimizer update",ylabel=f"Training loss ({size}-update mean)")
    va.set(xlabel="Optimizer update",ylabel="Full Vaihingen mIoU (%)")
    for a in (ax,va):
        a.legend(); a.grid(alpha=.2)
    with atomic_path(folder/"comparison.png") as temp:
        fig.savefig(temp,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--require-complete",action="store_true")
    a=p.parse_args()
    print(json.dumps(compare(a.folder,a.require_complete),ensure_ascii=False))
