#!/usr/bin/env python3
"""
capture_detection_dataset.py
=====================================================================
detection_train.sdf 의 사람표적 4종 + distractor 를 headless 카메라로
다양한 고도/각도/표적에서 렌더링하고, 표적 월드좌표를 핀홀 투영해
YOLO 라벨(class cx cy w h)을 직접 계산한다(검출기 불필요 → 라벨 정확).

phase_c 데이터셋과 동일 포맷:
  - 640x480 jpg
  - class: 0=human_lying, 1=human_standing, 2=human_floating
  - 라벨: "<cls> <cx> <cy> <w> <h>" (정규화, target 1개당 1줄; 화면밖이면 빈 파일=negative)

distractor(부표/보트/구조물)만 보이는 프레임 → 사람라벨 없음(negative).

렌더 경로: gz sim -s -r --headless-rendering (이 호스트 GPU 없음 → 소프트 GL).
카메라는 set_pose 서비스로 샷마다 이동.

출력 디렉토리(--out)에 images/ labels/ 평면 저장 + capture_manifest.json.
train/val 분할/기존셋 append 는 별도 단계(merge_into_phase_c.py)에서.
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time, signal, threading
import numpy as np

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

try:
    import cv2
except ImportError:
    sys.stderr.write("cv2 필요\n"); sys.exit(1)
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image as GzImage

REPO = "/home/ducksyss/ardupilot_gazebo"
WORLD = "detection_train"

# 표적: 이름, 월드 XY(detection_train.sdf 와 동일), z(몸 중심 근사), class, 수면footprint반경(m)
# class: 0=human_lying, 1=human_standing, 2=human_floating
# 반경은 모델 메쉬가 수면에 누운 사람 ~1.8m 길이 → 반경 ~1.0m 근사. floating/standing 별로 약간 조정.
TARGETS = [
    dict(name="target_swimming", xy=(-80.0, -60.0), z=0.4, cls=2, r=1.0),   # 헤엄=floating류
    dict(name="target_floating", xy=(70.0, -90.0),  z=0.2, cls=2, r=1.1),   # back-float
    dict(name="target_waving",   xy=(-50.0, 80.0),  z=0.25, cls=1, r=1.0),  # 손흔듦(상체)=standing류
    dict(name="target_standing", xy=(90.0, 70.0),   z=0.15, cls=1, r=1.1),  # 대자
]
# floating 자세(누워뜸)는 phase_c 의 human_floating(=2). swimming 도 수면 헤엄 → 2.
# waving/standing(상체세움/대자) → human_standing(=1). lying(=0)은 이 world 에 별도 없음.
TARGET_BY_NAME = {t["name"]: t for t in TARGETS}

IMG_W, IMG_H = 640, 480
HFOV = 1.047  # rad, world tmpl 과 일치


class FrameGrabber:
    def __init__(self, topic="/capture_cam/image"):
        self.node = Node()
        self.lock = threading.Lock()
        self.latest = None
        ok = self.node.subscribe(GzImage, topic, self._cb)
        if not ok:
            raise RuntimeError(f"subscribe 실패: {topic}")

    def _cb(self, msg: GzImage):
        try:
            w, h = msg.width, msg.height
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            if msg.pixel_format_type in (3,):  # RGB_INT8
                img = buf.reshape(h, w, 3)[:, :, ::-1].copy()  # ->BGR
            else:
                img = buf.reshape(h, w, 3)[:, :, ::-1].copy()
            with self.lock:
                self.latest = img
        except Exception as e:
            sys.stderr.write(f"cb err: {e}\n")

    def get(self):
        with self.lock:
            return None if self.latest is None else self.latest.copy()

    def wait_fresh(self, timeout=8.0):
        with self.lock:
            self.latest = None
        t0 = time.time()
        while time.time() - t0 < timeout:
            f = self.get()
            if f is not None:
                return f
            time.sleep(0.05)
        return None


def cam_intrinsics():
    fx = (IMG_W / 2.0) / math.tan(HFOV / 2.0)
    fy = fx  # square pixels
    cx, cy = IMG_W / 2.0, IMG_H / 2.0
    return fx, fy, cx, cy


def world_to_pixel(pw, cam_pos, cam_rpy):
    """월드점 pw(3,) -> 픽셀(u,v). 카메라 광축은 +X(gz camera 관례), z up.
       cam_rpy=(roll,pitch,yaw) 카메라 모델 pose. 아래보기는 pitch=+pi/2."""
    roll, pitch, yaw = cam_rpy
    # R: world->cam_model frame
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy_, sy = math.cos(yaw), math.sin(yaw)
    # Rz(yaw)Ry(pitch)Rx(roll)
    R = np.array([
        [cy_*cp, cy_*sp*sr - sy*cr, cy_*sp*cr + sy*sr],
        [sy*cp,  sy*sp*sr + cy_*cr, sy*sp*cr - cy_*sr],
        [-sp,    cp*sr,             cp*cr],
    ])
    d = np.array(pw) - np.array(cam_pos)
    pc = R.T @ d  # point in camera-model frame; optical axis = +X
    x_fwd = pc[0]
    if x_fwd <= 1e-3:
        return None
    fx, fy, cx, cy = cam_intrinsics()
    # gz camera optical: +X forward, +Y left, +Z up.
    # image u (right) = -Y, v (down) = -Z
    u = cx + fx * (-pc[1]) / x_fwd
    v = cy + fy * (-pc[2]) / x_fwd
    return u, v, x_fwd


def target_bbox(tgt, cam_pos, cam_rpy):
    """표적 footprint(반경 r 원 + 높이) 샘플점들을 투영해 enclosing box -> YOLO."""
    cx0, cy0 = tgt["xy"]
    z0 = tgt["z"]
    r = tgt["r"]
    pts = []
    for ang in np.linspace(0, 2*math.pi, 12, endpoint=False):
        for zz in (0.0, z0, z0 + 0.4):
            pts.append((cx0 + r*math.cos(ang), cy0 + r*math.sin(ang), zz))
    pts.append((cx0, cy0, z0))
    us, vs = [], []
    for p in pts:
        r2 = world_to_pixel(p, cam_pos, cam_rpy)
        if r2 is None:
            continue
        u, v, _ = r2
        us.append(u); vs.append(v)
    if not us:
        return None
    u0, u1 = min(us), max(us)
    v0, v1 = min(vs), max(vs)
    # clip to image
    cu0, cu1 = max(0.0, u0), min(IMG_W, u1)
    cv0, cv1 = max(0.0, v0), min(IMG_H, v1)
    if cu1 - cu0 < 2 or cv1 - cv0 < 2:
        return None  # 화면밖/너무작음
    # 중심이 화면 안인지 추가 확인
    ccx, ccy = (u0+u1)/2, (v0+v1)/2
    if not (0 <= ccx < IMG_W and 0 <= ccy < IMG_H):
        return None
    cx_n = ((cu0+cu1)/2) / IMG_W
    cy_n = ((cv0+cv1)/2) / IMG_H
    w_n = (cu1-cu0) / IMG_W
    h_n = (cv1-cv0) / IMG_H
    return tgt["cls"], cx_n, cy_n, w_n, h_n


def refine_bbox_seg(frame, proj_box, pad_px=14):
    """투영박스 proj_box=(cls,cxn,cyn,wn,hn) 를 시드로, 주변 ROI 에서
       표적 픽셀(비-파랑/난색)을 색분할해 타이트 박스로 보정.
       표적 못찾으면 None (= 화면밖/occluded → 라벨 제외)."""
    cls, cxn, cyn, wn, hn = proj_box
    cx = cxn*IMG_W; cy = cyn*IMG_H
    w = wn*IMG_W; h = hn*IMG_H
    x1 = int(max(0, cx - w/2 - pad_px)); y1 = int(max(0, cy - h/2 - pad_px))
    x2 = int(min(IMG_W, cx + w/2 + pad_px)); y2 = int(min(IMG_H, cy + h/2 + pad_px))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    roi = frame[y1:y2, x1:x2]  # BGR
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    # 물=파랑(B 우세). 표적=난색/밝음 → R>=B-10 이거나 밝기 편차 큰 픽셀.
    mask = ((r >= b - 8) | (g >= b + 12)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
    ys, xs = np.where(mask > 0)
    if len(xs) < 4:
        return None
    bx1, bx2 = xs.min(), xs.max()
    by1, by2 = ys.min(), ys.max()
    # 너무 큰 분할(ROI 거의 전부) → 신뢰못함, 투영박스 유지
    if (bx2-bx1) > 0.95*(x2-x1) and (by2-by1) > 0.95*(y2-y1):
        return proj_box
    ax1, ay1 = x1+bx1, y1+by1
    ax2, ay2 = x1+bx2, y1+by2
    if ax2-ax1 < 2 or ay2-ay1 < 2:
        return None
    return (cls, ((ax1+ax2)/2)/IMG_W, ((ay1+ay2)/2)/IMG_H,
            (ax2-ax1)/IMG_W, (ay2-ay1)/IMG_H)


def set_cam_pose(x, y, z, roll, pitch, yaw, timeout=3000):
    """gz service set_pose 로 capture_cam 이동."""
    req = (f'name: "capture_cam", position: {{x: {x}, y: {y}, z: {z}}}, '
           f'orientation: {{{quat_str(roll,pitch,yaw)}}}')
    cmd = ["gz", "service", "-s", f"/world/{WORLD}/set_pose",
           "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
           "--timeout", str(timeout), "--req", req]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and "true" in r.stdout.lower()


def quat_str(roll, pitch, yaw):
    cy_, sy = math.cos(yaw*0.5), math.sin(yaw*0.5)
    cp, sp = math.cos(pitch*0.5), math.sin(pitch*0.5)
    cr, sr = math.cos(roll*0.5), math.sin(roll*0.5)
    w = cr*cp*cy_ + sr*sp*sy
    x = sr*cp*cy_ - cr*sp*sy
    y = cr*sp*cy_ + sr*cp*sy
    z = cr*cp*sy - sr*sp*cy_
    return f"x: {x}, y: {y}, z: {z}, w: {w}"


def build_shot_plan(seed=0):
    """다양한 고도/각도/표적 샷 목록 생성.
       각 표적 위 상공에서 nadir + oblique 여러 고도. distractor-only 샷도 포함."""
    rng = np.random.default_rng(seed)
    shots = []
    alts = [10, 14, 18, 25, 32]
    for tgt in TARGETS:
        tx, ty = tgt["xy"]
        for alt in alts:
            # nadir (바로 위, pitch=+90deg 아래보기)
            jx, jy = rng.uniform(-2, 2, 2)
            shots.append(dict(kind="nadir", target=tgt["name"],
                              cam=(tx+jx, ty+jy, alt),
                              rpy=(0.0, math.pi/2, float(rng.uniform(0, 2*math.pi)))))
            # oblique: 옆에서 비스듬, 표적 향함
            for obl in (0.45, 0.8):  # rad from nadir
                horiz = alt * math.tan(obl)
                yaw_to = float(rng.uniform(0, 2*math.pi))
                cxp = tx - horiz*math.cos(yaw_to)
                cyp = ty - horiz*math.sin(yaw_to)
                pitch = math.pi/2 - obl
                shots.append(dict(kind="oblique", target=tgt["name"],
                                  cam=(cxp, cyp, alt),
                                  rpy=(0.0, pitch, yaw_to)))
    # distractor-only negatives: 부표/보트/플랫폼 위
    distractors = [(0,0,0.3), (-110,10,0.5), (40,-20,3.0), (120,-10,0.3)]
    for dx, dy, dz in distractors:
        for alt in (15, 30):
            shots.append(dict(kind="negative", target=None,
                              cam=(dx, dy, alt),
                              rpy=(0.0, math.pi/2, float(rng.uniform(0,2*math.pi)))))
    rng.shuffle(shots)
    return shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{REPO}/tools/detection_capture/out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0=all shots")
    ap.add_argument("--settle", type=float, default=0.8, help="pose 이동 후 안정 대기")
    args = ap.parse_args()

    os.makedirs(f"{args.out}/images", exist_ok=True)
    os.makedirs(f"{args.out}/labels", exist_ok=True)
    os.makedirs(f"{args.out}/annotated", exist_ok=True)

    # world tmpl -> 초기 카메라 pose 박아서 생성
    tmpl = open(f"{REPO}/tools/detection_capture/cam_world.sdf.tmpl").read()
    init_pose = "0 0 30 0 1.5708 0"
    world_sdf = f"/tmp/detection_capture_world.sdf"
    open(world_sdf, "w").write(tmpl.replace("__CAM_POSE__", init_pose))

    env = dict(os.environ)
    env["GZ_SIM_RESOURCE_PATH"] = f"{REPO}/models:{REPO}/worlds"
    env["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"

    print(f"[gz] launch server: {world_sdf}", flush=True)
    gz = subprocess.Popen(
        ["gz", "sim", "-s", "-r", "-v", "1", "--headless-rendering", world_sdf],
        env=env, stdout=open(f"{args.out}/gz.log","w"),
        stderr=subprocess.STDOUT, preexec_fn=os.setsid)

    def cleanup():
        try:
            os.killpg(os.getpgid(gz.pid), signal.SIGTERM)
        except Exception:
            pass
    import atexit; atexit.register(cleanup)

    time.sleep(8)  # gz 부팅 + sensors 시스템 로드
    grab = FrameGrabber("/capture_cam/image")
    # 첫 프레임 확보 확인
    f0 = grab.wait_fresh(timeout=15)
    if f0 is None:
        print("[FATAL] 카메라 토픽에서 프레임 못받음. gz.log 확인.", flush=True)
        subprocess.run(["tail","-20",f"{args.out}/gz.log"])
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
        for tgt in TARGETS:
            bb = target_bbox(tgt, cam_pos, cam_rpy)
            if bb is None:
                continue
            ref = refine_bbox_seg(frame, bb)
            if ref is None:
                continue  # 투영상 보이지만 픽셀상 표적없음(너무작음/occluded) → 라벨 제외
            bb = ref
            cls, cxn, cyn, wn, hn = bb
            # 최소 검출가능 크기 필터: 한 변 < 6px 는 학습가치 낮음 → 제외
            if wn*IMG_W < 6 or hn*IMG_H < 6:
                continue
            lines.append(f"{cls} {cxn:.6f} {cyn:.6f} {wn:.6f} {hn:.6f}")
            x1 = int((cxn-wn/2)*IMG_W); y1 = int((cyn-hn/2)*IMG_H)
            x2 = int((cxn+wn/2)*IMG_W); y2 = int((cyn+hn/2)*IMG_H)
            cv2.rectangle(ann, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(ann, f"c{cls}", (x1, max(0,y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        stem = f"capA_{s['kind']}_{i:04d}"
        cv2.imwrite(f"{args.out}/images/{stem}.jpg", frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        open(f"{args.out}/labels/{stem}.txt","w").write("\n".join(lines) + ("\n" if lines else ""))
        cv2.imwrite(f"{args.out}/annotated/{stem}.jpg", ann)
        if lines: n_pos += 1
        else: n_neg += 1
        manifest.append(dict(stem=stem, kind=s["kind"], target=s["target"],
                             cam=s["cam"], rpy=s["rpy"], n_labels=len(lines)))
        if i % 10 == 0:
            print(f"[{i}/{len(shots)}] pos={n_pos} neg={n_neg}", flush=True)

    json.dump(dict(n_shots=len(manifest), n_pos=n_pos, n_neg=n_neg,
                   classes={0:"human_lying",1:"human_standing",2:"human_floating"},
                   shots=manifest),
              open(f"{args.out}/capture_manifest.json","w"), indent=2)
    print(f"\n[done] images={len(manifest)} pos={n_pos} neg={n_neg} -> {args.out}", flush=True)
    cleanup()


if __name__ == "__main__":
    main()
