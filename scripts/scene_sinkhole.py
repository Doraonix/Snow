"""Concept A - "雪中天坑": the floor of a 450 m deep karst sinkhole in winter.
Stratified limestone walls ring the camera and converge to a round opening of
sky; frozen waterfalls hang from the ledges, snow-laden spruces fringe the rim,
mist pools in the pit and sunlight slants in through falling snow.
"""
import math
import random
import sys

import bpy
import numpy as np
from mathutils import Vector, noise

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import lib  # noqa: E402
import scene_forest as sf  # noqa: E402

FPS = 24
DURATION = 22.0
DEPTH = 450.0
SKY_STRENGTH, SUN_STRENGTH = 0.22, 9.0
SUN_ELEV, SUN_ROT = 48.0, 180.0

# ---------------------------------------------------------------------------
# wall shape
# ---------------------------------------------------------------------------
_rng = np.random.default_rng(42)
_thick = _rng.gamma(2.0, 7.0, 60) + 2.0
_zb = np.concatenate([[-5.0], -5.0 + np.cumsum(_thick)])
_A = _rng.uniform(-6.0, 4.5, 61)      # face lean within a layer (neg = overhang)
_J = _rng.uniform(1.0, 4.5, 61)       # ledge set-back at the top of a layer
_P = _rng.uniform(0.6, 2.5, 61)


def strata(theta, z):
    zz = z + 3.5 * noise.noise(Vector((math.cos(theta) * 2.0, math.sin(theta) * 2.0, z / 200.0)))
    k = int(np.searchsorted(_zb, zz) - 1)
    k = min(max(k, 0), len(_zb) - 2)
    s = (zz - _zb[k]) / (_zb[k + 1] - _zb[k])
    m = 1.0 + 0.6 * noise.noise(Vector((math.cos(theta) * 3.0 + k, math.sin(theta) * 3.0, k * 0.37)))
    base = _CUM[k]
    face = _A[k] * m * s ** _P[k]
    ledge = _J[k] * m * lib.smoothstep((s - 0.93) / 0.07)
    return base + face + ledge


_CUM = np.concatenate([[0.0], np.cumsum((_A + _J)[:-1])])
# remove the overall trend so the pit keeps the designed radius profile
_trend = np.polyfit(_zb, _CUM, 1)
_CUM = _CUM - np.polyval(_trend, _zb)


def wall_r(theta, z):
    c, s = math.cos(theta), math.sin(theta)
    r = 128.0 + 0.055 * z
    r += 20.0 * noise.fractal(Vector((c * 1.6, s * 1.6, z / 140.0)), 0.5, 2.0, 4)   # alcoves / buttresses
    r += 6.0 * noise.noise(Vector((c * 5.0, s * 5.0, z / 60.0 + 11.0)))
    r += strata(theta, z)
    r += 1.3 * noise.noise(Vector((c * 26.0, s * 26.0, z / 38.0 + 7.0)))             # vertical karst flutes
    r += 0.45 * noise.noise(Vector((c * 90.0, s * 90.0, z / 9.0 + 3.0)))
    if z < 45.0:                                                                         # snow-covered talus
        r -= 42.0 * (1.0 - z / 45.0) ** 2.2
    return r


def build_walls(mat_rock, n_th=960, n_z=760, n_rim=40):
    th = np.linspace(0, 2 * math.pi, n_th, endpoint=False)
    zs = np.linspace(-6.0, DEPTH + 2.0, n_z)
    V = np.empty((n_z + n_rim, n_th, 3), np.float32)
    for i, z in enumerate(zs):
        for j, t in enumerate(th):
            r = wall_r(t, z)
            V[i, j] = (r * math.cos(t), r * math.sin(t), z)
    # rounded rim rolling over into the plateau
    d = np.concatenate([[0.6], np.geomspace(1.5, 700, n_rim - 1)])
    for q in range(n_rim):
        for j, t in enumerate(th):
            r = wall_r(t, DEPTH + 2.0) + d[q]
            z = DEPTH + 2.0 + 7.0 * (1 - math.exp(-d[q] / 7.0)) + 1.2 * noise.noise(Vector((math.cos(t) * 8, math.sin(t) * 8, d[q] / 30)))
            V[n_z + q, j] = (r * math.cos(t), r * math.sin(t), z)
    f = lib.grid_faces(n_th, n_z + n_rim, wrap_u=True)[:, ::-1]      # inward normals
    me = lib.mesh_from_numpy("Walls", V.reshape(-1, 3), f)
    me.materials.append(mat_rock)
    return lib.new_object("Walls", me)


def build_floor(mat):
    n = 260
    u = np.linspace(-1, 1, n)
    g = np.sign(u) * np.abs(u) ** 1.6 * 150
    X, Y = np.meshgrid(g, g)
    Z = np.empty_like(X)
    for i in range(n):
        for j in range(n):
            x, y = X[i, j], Y[i, j]
            Z[i, j] = (1.2 * noise.noise(Vector((x / 30, y / 30, 1.5))) + 0.25 * noise.noise(Vector((x / 6, y / 8, 2.5)))
                       + 0.04 * noise.noise(Vector((x / 1.0, y / 2.5, 8.5))))
    Z += 0.0006 * (X ** 2 + Y ** 2) ** 1.0 * 0.05
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    me = lib.mesh_from_numpy("Floor", v, lib.grid_faces(n, n))
    me.materials.append(mat)
    ob = lib.new_object("Floor", me)
    sub = ob.modifiers.new("sub", 'SUBSURF'); sub.levels = 0; sub.render_levels = 1
    return ob


def build_icefall(name, th_c, half_w, z_bot, z_top, T, mat, seed):
    rng = np.random.default_rng(seed)
    r_mid = wall_r(th_c, (z_bot + z_top) / 2)
    dth = (half_w * 1.25) / r_mid
    nth = max(24, int(half_w * 2.5 / 0.35))
    nz = max(24, int((z_top - z_bot + 25) / 0.45))
    ths = np.linspace(th_c - dth, th_c + dth, nth)
    zs = np.linspace(z_bot - 20, z_top, nz)
    V = np.empty((nz, nth, 3), np.float32)
    off = rng.uniform(-50, 50)
    for i, z in enumerate(zs):
        for j, t in enumerate(ths):
            w = (t - th_c) * r_mid / half_w                       # -1.25 .. 1.25
            # irregular bottom edge (icicle fringe) and side edges
            zb = z_bot + 14 * noise.noise(Vector((t * 60 + off, 0.5, 0.2))) - 9 * abs(noise.noise(Vector((t * 400 + off, 3.3, 0.2))))
            edge = 1.0 + 0.45 * noise.noise(Vector((off, z / 9.0, 1.7))) + 0.15 * noise.noise(Vector((off, z / 2.5, 5.1)))
            prof = max(0.0, 1.0 - (w / edge) ** 2) ** 0.55
            hang = lib.smoothstep((z - zb) / 6.0)
            flutes = 0.5 + 0.35 * noise.noise(Vector((t * r_mid / 1.3 + off, z / 18.0, 0.3))) + 0.25 * abs(noise.noise(Vector((t * r_mid / 0.5 + off, z / 6.0, 2.3))))
            thick = T * prof * hang * flutes + 0.25 * prof * hang
            top = lib.smoothstep((z_top - z) / 8.0)
            thick *= 0.4 + 0.6 * top
            r = wall_r(t, z) - (thick - 0.35)
            V[i, j] = (r * math.cos(t), r * math.sin(t), z)
    f = lib.grid_faces(nth, nz)[:, ::-1]
    me = lib.mesh_from_numpy(name, V.reshape(-1, 3), f)
    me.materials.append(mat)
    return lib.new_object(name, me)


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------

def mat_rock():
    m = bpy.data.materials.new("Limestone")
    nt = m.node_tree; nt.nodes.clear(); N = lambda *a, **k: lib.node(nt, *a, **k); L = lambda a, b: lib.link(nt, a, b)
    out = N('ShaderNodeOutputMaterial', (1600, 0))
    tc = N('ShaderNodeTexCoord', (-1600, 0))
    mp = N('ShaderNodeMapping', (-1400, 300)); mp.inputs['Scale'].default_value = (1, 1, 0.06)
    L(tc.outputs['Object'], mp.inputs['Vector'])
    streak = N('ShaderNodeTexNoise', (-1150, 300)); streak.inputs['Scale'].default_value = 0.35; streak.inputs['Detail'].default_value = 6
    L(mp.outputs[0], streak.inputs['Vector'])
    mott = N('ShaderNodeTexNoise', (-1150, 0)); mott.inputs['Scale'].default_value = 0.08; mott.inputs['Detail'].default_value = 8
    L(tc.outputs['Object'], mott.inputs['Vector'])
    ramp = N('ShaderNodeValToRGB', (-850, 300))
    e = ramp.color_ramp.elements
    e[0].position = 0.35; e[0].color = (0.018, 0.017, 0.016, 1)
    e[1].position = 0.62; e[1].color = (0.20, 0.185, 0.165, 1)
    L(streak.outputs['Fac'], ramp.inputs[0])
    ramp2 = N('ShaderNodeValToRGB', (-850, 0))
    ramp2.color_ramp.elements[0].color = (0.45, 0.43, 0.41, 1); ramp2.color_ramp.elements[1].color = (1.05, 1.0, 0.92, 1)
    L(mott.outputs['Fac'], ramp2.inputs[0])
    col = N('ShaderNodeMix', (-550, 200), data_type='RGBA', blend_type='MULTIPLY'); col.inputs['Factor'].default_value = 1.0
    L(ramp.outputs[0], col.inputs[6]); L(ramp2.outputs[0], col.inputs[7])
    bn1 = N('ShaderNodeTexNoise', (-1150, -300)); bn1.inputs['Scale'].default_value = 1.2; bn1.inputs['Detail'].default_value = 10; bn1.inputs['Roughness'].default_value = 0.65
    L(tc.outputs['Object'], bn1.inputs['Vector'])
    crk = N('ShaderNodeTexVoronoi', (-1150, -500), feature='DISTANCE_TO_EDGE'); crk.inputs['Scale'].default_value = 0.35
    mpc = N('ShaderNodeMapping', (-1350, -500)); mpc.inputs['Scale'].default_value = (1, 1, 2.2)
    L(tc.outputs['Object'], mpc.inputs['Vector']); L(mpc.outputs[0], crk.inputs['Vector'])
    crm = N('ShaderNodeMapRange', (-900, -500)); crm.inputs['From Max'].default_value = 0.06
    L(crk.outputs['Distance'], crm.inputs['Value'])
    hsum = N('ShaderNodeMath', (-750, -350), operation='MULTIPLY_ADD'); hsum.inputs[1].default_value = 0.6
    L(crm.outputs[0], hsum.inputs[0]); L(bn1.outputs['Fac'], hsum.inputs[2])
    bump = N('ShaderNodeBump', (-550, -300)); bump.inputs['Strength'].default_value = 1.0; bump.inputs['Distance'].default_value = 0.6
    L(hsum.outputs[0], bump.inputs['Height'])
    rock = N('ShaderNodeBsdfPrincipled', (0, 200)); rock.inputs['Roughness'].default_value = 0.9
    L(col.outputs[2], rock.inputs['Base Color']); L(bump.outputs[0], rock.inputs['Normal'])
    # snow: on up-facing slopes + wind plastered patches on steep faces
    geo = N('ShaderNodeNewGeometry', (-1150, -600))
    sep = N('ShaderNodeSeparateXYZ', (-950, -600)); L(geo.outputs['Normal'], sep.inputs[0])
    sn = N('ShaderNodeTexNoise', (-1150, -850)); sn.inputs['Scale'].default_value = 0.25; sn.inputs['Detail'].default_value = 9; sn.inputs['Roughness'].default_value = 0.65
    L(tc.outputs['Object'], sn.inputs['Vector'])
    a1 = N('ShaderNodeMath', (-750, -650), operation='MULTIPLY_ADD'); a1.inputs[1].default_value = 0.6
    L(sn.outputs['Fac'], a1.inputs[0]); L(sep.outputs[2], a1.inputs[2])
    mk0 = N('ShaderNodeMapRange', (-550, -650)); mk0.inputs['From Min'].default_value = 0.78; mk0.inputs['From Max'].default_value = 0.84
    L(a1.outputs[0], mk0.inputs['Value'])
    # wind-plastered rime patches on steep faces
    mp2 = N('ShaderNodeMapping', (-1350, -1000)); mp2.inputs['Scale'].default_value = (1, 1, 0.35)
    L(tc.outputs['Object'], mp2.inputs['Vector'])
    rn = N('ShaderNodeTexNoise', (-1150, -1050)); rn.inputs['Scale'].default_value = 0.6; rn.inputs['Detail'].default_value = 10; rn.inputs['Roughness'].default_value = 0.7
    L(mp2.outputs[0], rn.inputs['Vector'])
    mk1 = N('ShaderNodeMapRange', (-750, -1000)); mk1.inputs['From Min'].default_value = 0.66; mk1.inputs['From Max'].default_value = 0.70
    L(rn.outputs['Fac'], mk1.inputs['Value'])
    mk = N('ShaderNodeMath', (-450, -800), operation='MAXIMUM')
    L(mk0.outputs[0], mk.inputs[0]); L(mk1.outputs[0], mk.inputs[1])
    snow = N('ShaderNodeBsdfPrincipled', (0, -400))
    snow.inputs['Base Color'].default_value = (0.86, 0.89, 0.94, 1)
    snow.inputs['Roughness'].default_value = 0.6
    snow.inputs['Subsurface Weight'].default_value = 0.5
    snow.inputs['Subsurface Radius'].default_value = (0.35, 0.55, 1.0)
    snow.inputs['Subsurface Scale'].default_value = 0.02
    bump2 = N('ShaderNodeBump', (-300, -500)); bump2.inputs['Strength'].default_value = 0.3; bump2.inputs['Distance'].default_value = 0.2
    L(sn.outputs['Fac'], bump2.inputs['Height']); L(bump2.outputs[0], snow.inputs['Normal'])
    mix = N('ShaderNodeMixShader', (800, 0))
    L(mk.outputs[0], mix.inputs[0]); L(rock.outputs[0], mix.inputs[1]); L(snow.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs['Surface'])
    return m


def mat_ice():
    m = bpy.data.materials.new("Ice")
    nt = m.node_tree; nt.nodes.clear(); N = lambda *a, **k: lib.node(nt, *a, **k); L = lambda a, b: lib.link(nt, a, b)
    out = N('ShaderNodeOutputMaterial', (900, 0))
    tc = N('ShaderNodeTexCoord', (-900, 0))
    mp = N('ShaderNodeMapping', (-700, 0)); mp.inputs['Scale'].default_value = (1, 1, 0.1)
    L(tc.outputs['Object'], mp.inputs['Vector'])
    nz = N('ShaderNodeTexNoise', (-500, 0)); nz.inputs['Scale'].default_value = 1.5; nz.inputs['Detail'].default_value = 6
    L(mp.outputs[0], nz.inputs['Vector'])
    ramp = N('ShaderNodeValToRGB', (-250, 150))
    ramp.color_ramp.elements[0].color = (0.35, 0.66, 0.82, 1)
    ramp.color_ramp.elements[1].color = (0.92, 0.95, 0.97, 1)
    L(nz.outputs['Fac'], ramp.inputs[0])
    bump = N('ShaderNodeBump', (-250, -150)); bump.inputs['Strength'].default_value = 0.4; bump.inputs['Distance'].default_value = 0.1
    L(nz.outputs['Fac'], bump.inputs['Height'])
    p = N('ShaderNodeBsdfPrincipled', (200, 0))
    p.inputs['Roughness'].default_value = 0.2
    p.inputs['IOR'].default_value = 1.31
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (0.25, 0.6, 1.0)
    p.inputs['Subsurface Scale'].default_value = 0.6
    p.inputs['Coat Weight'].default_value = 0.5
    p.inputs['Coat Roughness'].default_value = 0.08
    p.inputs['Coat IOR'].default_value = 1.31
    L(ramp.outputs[0], p.inputs['Base Color']); L(bump.outputs[0], p.inputs['Normal'])
    L(p.outputs[0], out.inputs['Surface'])
    return m


# ---------------------------------------------------------------------------

def build():
    sc = lib.reset()
    rnd = random.Random(5)
    ROCK = mat_rock()
    ICE = mat_ice()
    SNOW = lib.mat_snow("Snow", sparkle=True)
    build_walls(ROCK)
    build_floor(SNOW)
    falls = [(math.radians(95), 14, 150, 330, 7.0), (math.radians(38), 9, 230, 440, 5.0),
             (math.radians(160), 22, 60, 262, 9.0), (math.radians(222), 8, 300, 449, 4.0),
             (math.radians(300), 12, 120, 300, 6.0), (math.radians(340), 6, 330, 448, 3.5),
             (math.radians(260), 10, 20, 140, 5.5)]
    for i, (t, w, zb, zt, T) in enumerate(falls):
        build_icefall(f"IceFall{i}", t, w, zb, zt, T, ICE, 70 + i)

    # spruces: one library, used on the floor and along the rim
    tcoll, nvar = sf.make_tree_library(nvar=5, H=(24, 36), R0=(0.35, 0.6), crown=(0.06, 0.14),
                                       width=0.17, seed=8, prefix="S")
    pos, rot, scl, idx = [], [], [], []
    pts = []
    # rim
    for i in range(900):
        t = rnd.random() * 2 * math.pi
        d = 2.0 + 70 * rnd.random() ** 1.5
        r = wall_r(t, DEPTH + 2.0) + d
        z = DEPTH + 2.0 + 7.0 * (1 - math.exp(-d / 7.0)) - 0.6
        p = (r * math.cos(t), r * math.sin(t))
        if any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < 36 for q in pts[-60:]):
            continue
        pts.append(p)
        s = rnd.uniform(0.7, 1.15)
        lean = 0.12 * math.exp(-d / 6.0)
        pos.append((p[0], p[1], z)); rot.append((lean * math.sin(t), -lean * math.cos(t), rnd.uniform(0, 6.28)))
        scl.append((s, s, s)); idx.append(rnd.randrange(nvar))
    # floor forest
    fl = []
    for i in range(1200):
        x, y = rnd.uniform(-140, 140), rnd.uniform(-140, 140)
        t = math.atan2(y, x); r = math.hypot(x, y)
        if r > wall_r(t, 0.0) + 15:
            continue
        if abs(x) < 10 and -75 < y < 5:       # keep the camera path clear
            continue
        if any((x - q[0]) ** 2 + (y - q[1]) ** 2 < 49 for q in fl):
            continue
        fl.append((x, y))
        s = rnd.uniform(0.55, 1.05)
        pos.append((x, y, -0.8)); rot.append((rnd.uniform(-0.03, 0.03), rnd.uniform(-0.03, 0.03), rnd.uniform(0, 6.28)))
        scl.append((s, s, s)); idx.append(rnd.randrange(nvar))
    lib.scatter_object("Spruces", tcoll, pos, rot, scl, idx)

    # atmosphere: cold mist pooled in the pit, thinner air above
    lib.setup_sky(sc, SUN_ELEV, SUN_ROT, strength=SKY_STRENGTH, sun_disc=False)
    sun = lib.sun_lamp(sc, SUN_ELEV, SUN_ROT, strength=SUN_STRENGTH, angle_deg=0.6)
    air = lib.mat_volume("Air", density=0.0012, anisotropy=0.7, height_falloff=0.004,
                         noise_amount=0.45, noise_scale=0.012)
    lib.volume_box("AirVolume", (1200, 1200, 520), (0, 0, 255), air)

    flake = lib.mat_flake()
    lib.snowfall("SnowFar", 200000, (-40, -80, -1), (40, 0, 79), fall_speed=0.9, mat=flake, seed=11,
                 radius=(0.003, 0.009))
    lib.snowfall("SnowNear", 24000, (-8, -70, -1), (8, -10, 22), fall_speed=0.8, mat=flake, seed=23,
                 radius=(0.002, 0.006))

    cam = lib.make_camera(sc, lens=16.0, fstop=2.8, focus=10.0)
    total = int(DURATION * FPS)
    ss = lib.smoothstep

    def cam_at(f):
        t = (f - 1) / FPS
        pitch = 90.0 * ss((t - 1.5) / 14.5)
        yaw = -32.0 * ss(t / (DURATION - 1.0))
        k = ss(t / (DURATION - 1.0))
        loc = Vector((0.0, -62.0 + 40.0 * k, 1.8 + 14.0 * k))
        rot = (math.radians(90 + min(pitch, 89.9)), 0.0, math.radians(yaw))
        sun_k = 0.35 + 0.65 * ss((t - 3.0) / 12.0)
        return loc, rot, {(sun.data, 'energy'): SUN_STRENGTH * sun_k}

    lib.keyframe_camera(cam, range(1, total + 1), cam_at)
    return sc, total


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/sinkhole")
    ap.add_argument("--frames", default="1")
    ap.add_argument("--res", default="540x960")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--blend", default="")
    ap.add_argument("--glare", type=float, default=0.25)
    ap.add_argument("--exposure", type=float, default=2.2)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    t0 = time.time()
    sc, total = build()
    print(f"BUILD {time.time() - t0:.1f}s", flush=True)
    w, h = map(int, a.res.split("x"))
    lib.setup_render(sc, (w, h), a.samples, FPS, (1, total))
    sc.cycles.film_exposure = a.exposure
    if a.glare > 0:
        lib.add_glare(sc, strength=a.glare)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=a.blend, compress=True)
    for f in [int(x) for x in a.frames.split(",") if x]:
        sc.frame_set(f)
        sc.render.filepath = f"{a.out}_{f:04d}.png"
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"FRAME {f} {time.time() - t0:.1f}s", flush=True)
