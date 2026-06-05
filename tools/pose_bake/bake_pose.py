# bake_pose.py — Mixamo .dae 애니클립의 특정 프레임을 정적 포즈 mesh로 굽는다.
#
# 동작(핵심):
#   1. 입력 .dae(애니메이션 포함) import
#   2. scene.frame_set(N) 으로 그 프레임 포즈를 평가
#   3. 메쉬의 Armature modifier 를 그 프레임 상태로 apply
#      → 그 포즈의 deform 이 vertex 에 직접 구워짐(armature/animation 불필요)
#   4. armature 오브젝트 + 모든 action 삭제
#   5. .dae 로 export → <animation> 태그 0개, T-pose 가 아닌 그 프레임 포즈
#
# 단위: Mixamo 메쉬는 내부적으로 ~180 Blender-unit(cm) 크기.
#       기존 adam_*_pose2.dae 는 ~1.78m 로 export 됨(=cm→m, 0.01 스케일).
#       동일 컨벤션 위해 export 전 모든 오브젝트를 0.01 배 스케일 후 apply.
#
# 사용법:
#   blender --background --python bake_pose.py -- \
#       --input  <anim.dae> \
#       --frame  <N> \
#       --output <static.dae>
#
# 새 포즈 추가 예시 (Waving.dae 의 60프레임을 손흔드는 활성 포즈로):
#   blender --background --python bake_pose.py -- \
#       --input  /home/ducksyss/ardupilot_gazebo/models/survivor_adam/meshes/Waving.dae \
#       --frame  60 \
#       --output /home/ducksyss/ardupilot_gazebo/models/survivor_adam/meshes/adam_waving_active.dae

import bpy
import sys
import os


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    args = {"input": None, "frame": None, "output": None}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--input", "--frame", "--output"):
            args[a[2:]] = argv[i + 1]
            i += 2
        else:
            i += 1
    if not (args["input"] and args["frame"] and args["output"]):
        raise SystemExit("usage: -- --input <dae> --frame <N> --output <dae>")
    args["frame"] = int(args["frame"])
    return args


def despike_mesh(mobj, ratio=12.0, iters=4):
    """포즈 후 스킨 weight 오류로 튀어나간 vertex(스파이크) 정리.
    median edge length 의 ratio 배보다 긴 edge 에 연결된 vertex 를,
    그 vertex 의 '정상' 이웃들의 평균 위치로 끌어온다. iters 회 반복.
    Mixamo+collada import 의 bind-pose 오류로 일부 손/발 vertex 가 날아가는 문제 대응.
    """
    import statistics
    me = mobj.data
    moved_total = 0

    # 1단계: 메쉬 median 위치에서 비정상적으로 먼 vertex 를 절대거리로 클램프.
    #   median per-axis 위치를 기준으로, axis-wise median 절대편차(MAD)의
    #   큰 배수를 넘는 vertex 는 명백한 스파이크 → 가장 가까운 정상 이웃으로 스냅.
    coords = [v.co for v in me.vertices]
    n = len(coords)
    if n:
        med = [statistics.median([c[k] for c in coords]) for k in range(3)]
        devs = [sum(abs(c[k] - med[k]) for k in range(3)) for c in coords]
        mad = statistics.median(devs) or 1e-6
        far_thr = mad * 5.0
        # 인접 구성
        adj0 = [[] for _ in range(n)]
        for e in me.edges:
            adj0[e.vertices[0]].append(e.vertices[1])
            adj0[e.vertices[1]].append(e.vertices[0])
        is_out = [devs[i] > far_thr for i in range(n)]
        # 정상 이웃에 인접한 outlier 부터 그 이웃 위치로 스냅 → 정상화.
        # 군집 가장자리부터 안쪽으로 여러 번 전파(BFS 식).
        changed = True
        guard = 0
        while changed and guard < 30:
            changed = False
            guard += 1
            for vi in range(n):
                if not is_out[vi]:
                    continue
                cand = [nb for nb in adj0[vi] if not is_out[nb]]
                if cand:
                    nb = min(cand, key=lambda j: (me.vertices[j].co - me.vertices[vi].co).length)
                    me.vertices[vi].co = me.vertices[nb].co.copy()
                    is_out[vi] = False
                    moved_total += 1
                    changed = True
        # 그래도 남은(완전 고립) outlier 는 메쉬 median 으로
        import mathutils
        med_vec = mathutils.Vector(med)
        for vi in range(n):
            if is_out[vi]:
                me.vertices[vi].co = med_vec.copy()
                moved_total += 1
        me.update()

    # 2단계: edge 길이 비율 기반 반복 평활(잔여 스파이크)
    for _ in range(iters):
        # 이웃 인접 리스트 + edge 길이
        adj = [[] for _ in range(len(me.vertices))]
        elens = []
        for e in me.edges:
            a, b = e.vertices[0], e.vertices[1]
            L = (me.vertices[a].co - me.vertices[b].co).length
            elens.append(L)
            adj[a].append((b, L))
            adj[b].append((a, L))
        if not elens:
            break
        med = statistics.median(elens)
        thr = med * ratio
        moved = 0
        for vi, nbrs in enumerate(adj):
            if not nbrs:
                continue
            long_edges = [L for (_, L) in nbrs if L > thr]
            if not long_edges:
                continue
            # 정상(짧은) 이웃들의 평균으로 이동
            good = [me.vertices[nb].co for (nb, L) in nbrs if L <= thr]
            if not good:
                # 모든 이웃이 길면, 이웃 전체 평균(최소한 끌어옴)
                good = [me.vertices[nb].co for (nb, _) in nbrs]
            avg = good[0].copy()
            for g in good[1:]:
                avg += g
            avg /= len(good)
            me.vertices[vi].co = avg
            moved += 1
        moved_total += moved
        if moved == 0:
            break
    me.update()
    return moved_total


def apply_all_modifiers(mobj):
    bpy.context.view_layer.objects.active = mobj
    # shape key 가 있으면 modifier apply 가 막히므로 먼저 제거
    if mobj.data.shape_keys:
        for sk in list(mobj.data.shape_keys.key_blocks):
            mobj.shape_key_remove(sk)
    applied = 0
    for mod in list(mobj.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
            applied += 1
        except RuntimeError as e:
            print("WARN modifier_apply failed on %s/%s: %s"
                  % (mobj.name, mod.name, e))
    return applied


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.collada_import(filepath=args["input"])

    scene = bpy.context.scene

    # 요청 프레임으로 이동 → armature 가 그 프레임 포즈로 평가됨
    scene.frame_set(args["frame"])
    bpy.context.view_layer.update()

    # 메쉬의 modifier(특히 Armature) 를 현재 프레임 상태로 apply → deform 굽기
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    n_applied = 0
    n_despiked = 0
    for mobj in mesh_objs:
        n_applied += apply_all_modifiers(mobj)
        n_despiked += despike_mesh(mobj)

    # armature 오브젝트 삭제(메쉬는 이미 정적으로 구워짐)
    n_armatures = 0
    for obj in list(bpy.data.objects):
        if obj.type == "ARMATURE":
            n_armatures += 1
            bpy.data.objects.remove(obj, do_unlink=True)

    # cm → m: 남은 모든 오브젝트를 0.01 배 후 스케일 apply
    bpy.ops.object.select_all(action="DESELECT")
    remaining = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in remaining:
        o.select_set(True)
    if remaining:
        bpy.context.view_layer.objects.active = remaining[0]
        for o in remaining:
            o.scale = (o.scale[0] * 0.01, o.scale[1] * 0.01, o.scale[2] * 0.01)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # 모든 애니메이션/액션 제거
    for obj in bpy.data.objects:
        obj.animation_data_clear()
        if obj.data and hasattr(obj.data, "animation_data_clear"):
            obj.data.animation_data_clear()
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)

    bpy.context.view_layer.update()

    os.makedirs(os.path.dirname(os.path.abspath(args["output"])), exist_ok=True)
    bpy.ops.wm.collada_export(
        filepath=args["output"],
        include_animations=False,
        apply_modifiers=True,
        triangulate=True,
        selected=False,
    )

    print("BAKE_DONE armatures_removed=%d modifiers_applied=%d despiked_verts=%d frame=%d -> %s"
          % (n_armatures, n_applied, n_despiked, args["frame"], args["output"]))


if __name__ == "__main__":
    main()
