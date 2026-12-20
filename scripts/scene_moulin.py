"""Concept C - "冰川竖井": looking up a 120 m glacier moulin. Scalloped, layered
blue ice walls spiral up to a ragged opening rimmed with snow cornices and
icicles; daylight glows through the ice and snow drifts down the shaft.
"""
import math
import sys

import bpy
import numpy as np
from mathutils import Vector, noise

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import lib  # noqa: E402

FPS = 24
DURATION = 22.0
DEPTH = 78.0
SKY_STRENGTH, SUN_STRENGTH = 0.22, 9.0
SUN_ELEV, SUN_ROT = 62.0, 180.0


def shaft_r(t, z):
    c, s = math.cos(t), math.sin(t)
    # shaft spirals slightly and narrows towards the top
    zn = max(z, 0.0) / DEPTH
    r = 6.0 + 13.0 * zn ** 1.6
    tw = t - z * 0.008
    cw, sw = math.cos(tw), math.sin(tw)
    r += (1.6 + 2.5 * zn) * noise.fractal(Vector((cw * 1.2, sw * 1.2, z / 18.0)), 0.5, 2.0, 3)
    # meltwater scallops (shallow dish-shaped hollows)
    v = noise.cell(Vector((cw * r / 1.4, sw * r / 1.4, z / 1.1)))
    r += 0.35 * v
    # horizontal annual layering ridges
    r += 0.25 * math.sin(z * 1.7 + 2.0 * noise.noise(Vector((cw, sw, z / 30))))
    if z < 6:
        r += 3.0 * (1 - z / 6) ** 2      # widening plunge pool at the bottom
    return r


def build_shaft(mat_ice, mat_snow, n_th=520, n_z=900):
    th = np.linspace(0, 2 * math.pi, n_th, endpoint=False)
    zs = np.linspace(-1.0, DEPTH, n_z)
    n_rim = 30
    V = np.empty((n_z + n_rim, n_th, 3), np.float32)
    for i, z in enumerate(zs):
        for j, t in enumerate(th):
            r = shaft_r(t, z)
            V[i, j] = (r * math.cos(t), r * math.sin(t), z)
    d = np.concatenate([[0.3], np.geomspace(0.8, 300, n_rim - 1)])
    for q in range(n_rim):
        for j, t in enumerate(th):
            r = shaft_r(t, DEPTH) + d[q]
            z = DEPTH + 2.0 * (1 - math.exp(-d[q] / 2.0)) + 0.6 * noise.noise(Vector((math.cos(t) * 6, math.sin(t) * 6, d[q] / 10)))
            V[n_z + q, j] = (r * math.cos(t), r * math.sin(t), z)
    f = lib.grid_faces(n_th, n_z + n_rim, wrap_u=True)[:, ::-1]
    me = lib.mesh_from_numpy("Shaft", V.reshape(-1, 3), f)
    me.materials.append(mat_ice)
    ob = lib.new_object("Shaft", me)
    return ob


def mat_glacier():
    m = bpy.data.materials.new("GlacierIce")
    nt = m.node_tree; nt.nodes.clear(); N = lambda *a, **k: lib.node(nt, *a, **k); L = lambda a, b: lib.link(nt, a, b)
    out = N('ShaderNodeOutputMaterial', (1200, 0))
    tc = N('ShaderNodeTexCoord', (-1200, 0))
    sep = N('ShaderNodeSeparateXYZ', (-1000, 300)); L(tc.outputs['Object'], sep.inputs[0])
    # layering: bands in z, distorted
    wav = N('ShaderNodeTexWave', (-750, 300), wave_type='BANDS', bands_direction='Z')
    wav.inputs['Scale'].default_value = 0.08; wav.inputs['Distortion'].default_value = 6.0; wav.inputs['Detail'].default_value = 4
    L(tc.outputs['Object'], wav.inputs['Vector'])
    nz = N('ShaderNodeTexNoise', (-750, 0)); nz.inputs['Scale'].default_value = 0.4; nz.inputs['Detail'].default_value = 6
    L(tc.outputs['Object'], nz.inputs['Vector'])
    mixv = N('ShaderNodeMath', (-500, 200), operation='MULTIPLY_ADD'); mixv.inputs[1].default_value = 0.6
    L(wav.outputs['Fac'], mixv.inputs[0]); L(nz.outputs['Fac'], mixv.inputs[2])
    ramp = N('ShaderNodeValToRGB', (-250, 200))
    e = ramp.color_ramp.elements
    e[0].position = 0.25; e[0].color = (0.18, 0.55, 0.78, 1)
    e[1].position = 0.95; e[1].color = (0.80, 0.93, 0.98, 1)
    ramp.color_ramp.elements.new(0.6).color = (0.40, 0.75, 0.90, 1)
    L(mixv.outputs[0], ramp.inputs[0])
    bn = N('ShaderNodeTexNoise', (-750, -300)); bn.inputs['Scale'].default_value = 3.0; bn.inputs['Detail'].default_value = 8
    L(tc.outputs['Object'], bn.inputs['Vector'])
    bump = N('ShaderNodeBump', (-250, -300)); bump.inputs['Strength'].default_value = 0.25; bump.inputs['Distance'].default_value = 0.05
    L(bn.outputs['Fac'], bump.inputs['Height'])
    p = N('ShaderNodeBsdfPrincipled', (200, 0))
    p.inputs['Roughness'].default_value = 0.3
    p.inputs['IOR'].default_value = 1.31
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (0.15, 0.55, 1.0)
    p.inputs['Subsurface Scale'].default_value = 1.2
    p.inputs['Coat Weight'].default_value = 0.35
    p.inputs['Coat Roughness'].default_value = 0.06
    p.inputs['Coat IOR'].default_value = 1.31
    L(ramp.outputs[0], p.inputs['Base Color']); L(bump.outputs[0], p.inputs['Normal'])
    # snow lying on up-facing ledges of the shaft
    geo = N('ShaderNodeNewGeometry', (-750, -600))
    sp = N('ShaderNodeSeparateXYZ', (-550, -600)); L(geo.outputs['Normal'], sp.inputs[0])
    mk = N('ShaderNodeMapRange', (-300, -600)); mk.inputs['From Min'].default_value = 0.55; mk.inputs['From Max'].default_value = 0.7
    L(sp.outputs[2], mk.inputs['Value'])
    snow = N('ShaderNodeBsdfPrincipled', (200, -500))
    snow.inputs['Base Color'].default_value = (0.88, 0.91, 0.96, 1)
    snow.inputs['Roughness'].default_value = 0.6
    snow.inputs['Subsurface Weight'].default_value = 0.6
    snow.inputs['Subsurface Radius'].default_value = (0.35, 0.55, 1.0)
    snow.inputs['Subsurface Scale'].default_value = 0.03
    mix = N('ShaderNodeMixShader', (800, 0))
    L(mk.outputs[0], mix.inputs[0]); L(p.outputs[0], mix.inputs[1]); L(snow.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs['Surface'])
    return m


def icicles(mat, rng, n=420):
    """Icicles hanging from the rim lip and from a few ledges."""
    from scene_forest import MeshAcc
    acc = MeshAcc()
    seg = 8
    for k in range(n):
        if k < n * 0.7:
            z0 = DEPTH - rng.uniform(0.0, 1.5)
        else:
            z0 = rng.uniform(30, DEPTH - 5)
        t = rng.uniform(0, 2 * math.pi)
        r = shaft_r(t, z0) - 0.15
        L = rng.uniform(0.4, 4.5) * (1.5 if z0 > DEPTH - 2 else 0.7)
        R = rng.uniform(0.05, 0.22) * (L / 3.0) ** 0.5
        nr = 12
        v = []
        for i in range(nr + 1):
            u = i / nr
            rad = R * (1 - u) ** 1.3 * (1 + 0.15 * math.sin(u * 25 + k))
            zz = z0 - u * L
            for j in range(seg):
                a = 2 * math.pi * j / seg
                v.append((r * math.cos(t) + rad * math.cos(a), r * math.sin(t) + rad * math.sin(a), zz))
        f = lib.grid_faces(seg, nr + 1, wrap_u=True)
        tri = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        acc.add(np.array(v, np.float32), tri)
    me = acc.build("Icicles"); me.materials.append(mat)
    return lib.new_object("Icicles", me)


def mat_clear_ice():
    m = bpy.data.materials.new("ClearIce")
    nt = m.node_tree; nt.nodes.clear()
    out = lib.node(nt, 'ShaderNodeOutputMaterial', (400, 0))
    p = lib.node(nt, 'ShaderNodeBsdfPrincipled', (0, 0))
    p.inputs['Base Color'].default_value = (0.85, 0.95, 1.0, 1)
    p.inputs['Transmission Weight'].default_value = 1.0
    p.inputs['Roughness'].default_value = 0.05
    p.inputs['IOR'].default_value = 1.31
    lib.link(nt, p.outputs[0], out.inputs['Surface'])
    return m


def build():
    sc = lib.reset()
    rng = np.random.default_rng(4)
    ICE = mat_glacier()
    SNOW = lib.mat_snow("Snow", sparkle=True)
    build_shaft(ICE, SNOW)
    icicles(mat_clear_ice(), rng)
    # snow floor of the plunge pool
    n = 120
    xs = np.linspace(-16, 16, n)
    X, Y = np.meshgrid(xs, xs)
    Z = np.array([[0.4 * noise.noise(Vector((x / 3, y / 3, 0.5))) + 0.08 * noise.noise(Vector((x, y, 3.0))) for x in xs] for y in xs])
    me = lib.mesh_from_numpy("Floor", np.stack([X, Y, Z], -1).reshape(-1, 3), lib.grid_faces(n, n))
    me.materials.append(SNOW)
    lib.new_object("Floor", me)

    lib.setup_sky(sc, SUN_ELEV, SUN_ROT, strength=SKY_STRENGTH, sun_disc=False)
    sun = lib.sun_lamp(sc, SUN_ELEV, SUN_ROT, strength=SUN_STRENGTH, angle_deg=0.6)
    air = lib.mat_volume("Air", density=0.006, anisotropy=0.7, noise_amount=0.4, noise_scale=0.06)
    lib.volume_box("AirVolume", (80, 80, 140), (0, 0, 65), air)
    flake = lib.mat_flake()
    lib.snowfall("SnowFar", 120000, (-14, -14, -1), (14, 14, 59), fall_speed=0.9, mat=flake, seed=11)
    lib.snowfall("SnowNear", 20000, (-5, -5, -1), (5, 5, 11), fall_speed=0.8, mat=flake, seed=23,
                 radius=(0.002, 0.006))

    cam = lib.make_camera(sc, lens=16.0, fstop=2.8, focus=6.0)
    total = int(DURATION * FPS)
    ss = lib.smoothstep

    def cam_at(f):
        t = (f - 1) / FPS
        pitch = 90.0 * ss((t - 1.5) / 14.5)
        yaw = -40.0 * ss(t / (DURATION - 1.0))
        k = ss(t / (DURATION - 1.0))
        loc = Vector((0.0, -3.0 + 3.0 * k, 1.6 + 7.0 * k))
        rot = (math.radians(90 + min(pitch, 89.9)), 0.0, math.radians(yaw))
        sun_k = 0.35 + 0.65 * ss((t - 3.0) / 12.0)
        return loc, rot, {(sun.data, 'energy'): SUN_STRENGTH * sun_k}

    lib.keyframe_camera(cam, range(1, total + 1), cam_at)
    return sc, total


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/moulin")
    ap.add_argument("--frames", default="1")
    ap.add_argument("--res", default="540x960")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--blend", default="")
    ap.add_argument("--glare", type=float, default=0.25)
    ap.add_argument("--exposure", type=float, default=2.5)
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
