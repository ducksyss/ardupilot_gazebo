#!/usr/bin/env python3
"""
merge_into_phase_c.py  (gpu-trainer 에서 실행)
=====================================================================
capture_detection_dataset.py 산출(capFULL_*/images,labels)을
기존 phase_c_composed 에 "보강"으로 합쳐 새 데이터셋 dir 를 만든다.

원본 무손상:
  - 기존 phase_c_composed 는 읽기만. 새 dir(phase_c_composed_aug)로 복사 후 append.
  - 기존셋 train/val 비율 유지(= 보강분도 동일 비율로 분할).
  - 보강 이미지 stem 은 이미 capA_ prefix → 충돌 없음.

YOLO 포맷/클래스 동일: 0=human_lying 1=human_standing 2=human_floating
"""
from __future__ import annotations
import argparse, glob, json, os, random, shutil

BASE = os.path.expanduser("~/sea-mamba/datasets")


def count_split(ds):
    tr = len(glob.glob(f"{ds}/images/train/*"))
    va = len(glob.glob(f"{ds}/images/val/*"))
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True,
                    help="capFULL_* 디렉토리들 (images/ labels/ 평면)")
    ap.add_argument("--base-ds", default=f"{BASE}/phase_c_composed")
    ap.add_argument("--out-ds", default=f"{BASE}/phase_c_composed_aug")
    ap.add_argument("--val-frac", type=float, default=-1,
                    help="-1=기존셋 val비율 자동")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tr0, va0 = count_split(args.base_ds)
    val_frac = args.val_frac if args.val_frac >= 0 else va0/(tr0+va0)
    print(f"[base] {args.base_ds} train={tr0} val={va0} val_frac={val_frac:.3f}")

    # 1) 기존셋 통째 복사(원본 무손상)
    if os.path.exists(args.out_ds):
        print(f"[skip-copy] {args.out_ds} 이미 존재 → append 만")
    else:
        print(f"[copy] {args.base_ds} -> {args.out_ds}")
        shutil.copytree(args.base_ds, args.out_ds)
    for s in ("train", "val"):
        os.makedirs(f"{args.out_ds}/images/{s}", exist_ok=True)
        os.makedirs(f"{args.out_ds}/labels/{s}", exist_ok=True)

    # 2) 보강분 수집 (src 별 tag 로 stem 충돌 방지: 여러 seed 가 같은 인덱스 재사용)
    stems = []
    for si, src in enumerate(args.src):
        tag = os.path.basename(src.rstrip("/")).replace("capFULL_", "")  # s0,s1,...
        for img in sorted(glob.glob(f"{src}/images/*.jpg")):
            base = os.path.splitext(os.path.basename(img))[0]
            lbl = f"{src}/labels/{base}.txt"
            if os.path.exists(lbl):
                stem = f"{base}_{tag}"  # 충돌방지
                stems.append((img, lbl, stem))
    rng = random.Random(args.seed)
    rng.shuffle(stems)
    n_val = int(round(len(stems)*val_frac))
    val_set = set(range(n_val))

    added = dict(train=0, val=0)
    pos = neg = 0
    cls_cnt = {0:0,1:0,2:0}
    for i, (img, lbl, stem) in enumerate(stems):
        split = "val" if i in val_set else "train"
        shutil.copy(img, f"{args.out_ds}/images/{split}/{stem}.jpg")
        shutil.copy(lbl, f"{args.out_ds}/labels/{split}/{stem}.txt")
        added[split] += 1
        body = open(lbl).read().strip()
        if body:
            pos += 1
            for line in body.splitlines():
                cls_cnt[int(line.split()[0])] += 1
        else:
            neg += 1

    tr1, va1 = count_split(args.out_ds)
    # data.yaml 갱신
    open(f"{args.out_ds}/data.yaml","w").write(
        f"# phase_c_composed + sim-capture 보강(capA, detection_train.sdf)\n"
        f"path: {args.out_ds}\ntrain: images/train\nval: images/val\nnc: 3\n"
        f"names:\n  0: human_lying\n  1: human_standing\n  2: human_floating\n")
    summary = dict(base=args.base_ds, out=args.out_ds,
                   base_train=tr0, base_val=va0,
                   added_train=added["train"], added_val=added["val"],
                   added_pos=pos, added_neg=neg, added_class_instances=cls_cnt,
                   final_train=tr1, final_val=va1)
    json.dump(summary, open(f"{args.out_ds}/merge_summary.json","w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
