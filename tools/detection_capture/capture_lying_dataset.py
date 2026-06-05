#!/usr/bin/env python3
"""
capture_lying_dataset.py  (gpu-trainer 에서 실행)
=====================================================================
class 0 (human_lying) 보강 전용 추출기.

기존 capture_detection_dataset.py(4표적 world)에는 누운자세 표적이 없어
class 0 보강이 0 이었다. 이 스크립트는 survivor_adam_lying(production lying
모델, 무수정) 만 배치한 별도 world(cam_world_lying.sdf.tmpl)에서 다양한
고도/각도로 렌더링하고 class 0 라벨을 추출한다.

핀홀 투영·색분할 보정·라벨필터·gz 기동 로직은 capture_detection_dataset.py
의 함수를 그대로 import 해서 재사용한다(동일 포맷·동일 품질 보증).

phase_c 포맷 동일:
  - 640x480 jpg
  - class 0=human_lying (이 스크립트는 0 만 생성)
  - 라벨: "<cls> <cx> <cy> <w> <h>" (정규화); 화면밖/너무작음 = negative(빈 파일)

출력(--out)에 images/ labels/ annotated/ 평면 저장 + capture_manifest.json.
train/val 분할/병합은 merge_into_phase_c.py(--out-ds phase_c_composed_aug2,
--base-ds phase_c_composed) 에서.
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time, signal
import numpy as np

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

try:
    import cv2
except ImportError:
    sys.stderr.write("cv2 필요\n"); sys.exit(1)

# 동일 디렉토리의 4표적 추출기에서 검증된 함수 재사용
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capture_detection_dataset as cap
from capture_detection_dataset import (
    FrameGrabber, target_bbox, refine_bbox_seg, set_cam_pose,
    IMG_W, IMG_H,
)

REPO = "/home/ducksyss/ardupilot_gazebo"
WORLD = "detection_train_lying"

# 누운 표적 4개. 위치는 lying world tmpl 과 동일. class 0.
# 누운 사람 ~1.8m 길이 → 수면 footprint 반경 ~1.0m 근사(4표적 rig 와 동일 근사).
TARGETS_LYING = [
    dict(name="target_lying_a", xy=(-80.0, -60.0), z=0.2, cls=0, r=1.0),
    dict(name="target_lying_b", xy=(70.0, -90.0),  z=0.2, cls=0, r=1.0),
    dict(name="target_lying_c", xy=(-50.0, 80.0),  z=0.2, cls=0, r=1.0),
    dict(name="target_lying_d", xy=(90.0, 70.0),   z=0.2, cls=0, r=1.0),
]


def build_shot_plan(seed=0):
    """누운 표적 4개 위 상공 nadir + oblique 여러 고도."""
    rng = np.random.default_rng(seed)
    shots = []
    # 누운 표적은 얇아(폭 ~0.5m) 고고도/oblique 에서 6px 필터에 자주 걸린다.
    # 저고도 위주 밴드로 positive 수율을 높여 class 0 보강량 확보.
    alts = [8, 10, 12, 14, 16, 18, 22]
    for tgt in TARGETS_LYING:
        tx, ty = tgt["xy"]
        for alt in alts:
            jx, jy = rng.uniform(-2, 2, 2)
            shots.append(dict(kind="nadir", target=tgt["name"],
                              cam=(tx+jx, ty+jy, alt),
                              rpy=(0.0, math.pi/2, float(rng.uniform(0, 2*math.pi)))))
            for obl in (0.45, 0.8):
                horiz = alt * math.tan(obl)
                yaw_to = float(rng.uniform(0, 2*math.pi))
                cxp = tx - horiz*math.cos(yaw_to)
                cyp = ty - horiz*math.sin(yaw_to)
                pitch = math.pi/2 - obl
                shots.append(dict(kind="oblique", target=tgt["name"],
                                  cam=(cxp, cyp, alt),
                                  rpy=(0.0, pitch, yaw_to)))
    rng.shuffle(shots)
    return shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{REPO}/tools/detection_capture/out_lying")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0=all shots")
    ap.add_argument("--settle", type=float, default=0.8)
    args = ap.parse_args()

    os.makedirs(f"{args.out}/images", exist_ok=True)
    os.makedirs(f"{args.out}/labels", exist_ok=True)
    os.makedirs(f"{args.out}/annotated", exist_ok=True)

    # lying world tmpl 로딩 + 초기 카메라 pose
    tmpl = open(f"{REPO}/tools/detection_capture/cam_world_lying.sdf.tmpl").read()
    init_pose = "0 0 30 0 1.5708 0"
    world_sdf = "/tmp/detection_capture_lying_world.sdf"
    open(world_sdf, "w").write(tmpl.replace("__CAM_POSE__", init_pose))

    # cap 모듈 전역 WORLD(set_cam_pose 가 참조) 를 lying world 로 교체
    cap.WORLD = WORLD

    env = dict(os.environ)
    env["GZ_SIM_RESOURCE_PATH"] = f"{REPO}/models:{REPO}/worlds"
    env["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"

    print(f"[gz] launch server: {world_sdf}", flush=True)
    gz = subprocess.Popen(
        ["gz", "sim", "-s", "-r", "-v", "1", "--headless-rendering", world_sdf],
        env=env, stdout=open(f"{args.out}/gz.log", "w"),
        stderr=subprocess.STDOUT, preexec_fn=os.setsid)

    def cleanup():
        try:
            os.killpg(os.getpgid(gz.pid), signal.SIGTERM)
        except Exception:
            pass
    import atexit; atexit.register(cleanup)

    time.sleep(8)
    grab = FrameGrabber("/capture_cam/image")
    f0 = grab.wait_fresh(timeout=15)
    if f0 is None:
        print("[FATAL] 카메라 토픽에서 프레임 못받음. gz.log 확인.", flush=True)
        subprocess.run(["tail", "-20", f"{args.out}/gz.log"])
        sys.exit(2)
    print(f"[ok] first frame {f0.shape}", flush=True)

    shots = build_shot_plan(args.seed)
    if args.limit:
        shots = shots[:args.limit]
    manifest = []
    n_pos = n_neg = 0
    for i, s in enumerate(shots):
        cx_, cy_, cz_ = s["cam"]
        roll, pitch, yaw = s["rpy"]
        if not set_cam_pose(cx_, cy_, cz_, roll, pitch, yaw):
            print(f"[warn] set_pose 실패 shot {i}", flush=True)
            continue
        time.sleep(args.settle)
        frame = grab.wait_fresh(timeout=6)
        if frame is None:
            print(f"[warn] no frame shot {i}", flush=True)
            continue
        cam_pos = (cx_, cy_, cz_)
        cam_rpy = (roll, pitch, yaw)
        lines = []
        ann = frame.copy()
        for tgt in TARGETS_LYING:
            bb = target_bbox(tgt, cam_pos, cam_rpy)
            if bb is None:
                continue
            ref = refine_bbox_seg(frame, bb)
            if ref is None:
                continue
            bb = ref
            cls, cxn, cyn, wn, hn = bb
            if wn*IMG_W < 6 or hn*IMG_H < 6:
                continue
            lines.append(f"{cls} {cxn:.6f} {cyn:.6f} {wn:.6f} {hn:.6f}")
            x1 = int((cxn-wn/2)*IMG_W); y1 = int((cyn-hn/2)*IMG_H)
            x2 = int((cxn+wn/2)*IMG_W); y2 = int((cyn+hn/2)*IMG_H)
            cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(ann, f"c{cls}", (x1, max(0, y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        stem = f"capL_{s['kind']}_{i:04d}"
        cv2.imwrite(f"{args.out}/images/{stem}.jpg", frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        open(f"{args.out}/labels/{stem}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
        cv2.imwrite(f"{args.out}/annotated/{stem}.jpg", ann)
        if lines: n_pos += 1
        else: n_neg += 1
        manifest.append(dict(stem=stem, kind=s["kind"], target=s["target"],
                             cam=s["cam"], rpy=s["rpy"], n_labels=len(lines)))
        if i % 10 == 0:
            print(f"[{i}/{len(shots)}] pos={n_pos} neg={n_neg}", flush=True)

    json.dump(dict(n_shots=len(manifest), n_pos=n_pos, n_neg=n_neg,
                   classes={0: "human_lying"},
                   shots=manifest),
              open(f"{args.out}/capture_manifest.json", "w"), indent=2)
    print(f"\n[done] images={len(manifest)} pos={n_pos} neg={n_neg} -> {args.out}", flush=True)
    cleanup()


if __name__ == "__main__":
    main()
