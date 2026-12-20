"""Concept B - "雪林穹顶": giant snow-laden conifers rising around a clearing,
seen from the forest floor. The camera tilts from a level gaze to the zenith
while craning up and slowly spiralling; trunks converge like painted columns
toward a bright opening where the sun breaks through falling snow.
"""
import math
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, noise

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import lib  # noqa: E402

FPS = 24
DURATION = 22.0
SKY_STRENGTH, SUN_STRENGTH = 0.22, 9.0
SUN_ELEV, SUN_ROT = 76.0, 38.0


# ---------------------------------------------------------------------------
# materials specific to the forest
# ---------------------------------------------------------------------------

def mat_bark():
    m = bpy.data.materials.new("Bark")
    nt = m.node_tree; nt.nodes.clear(); N = lambda *a, **k: lib.node(nt, *a, **k); L = lambda a, b: lib.link(nt, a, b)
    out = N('ShaderNodeOutputMaterial', (1400, 0))
    tc = N('ShaderNodeTexCoord', (-1400, 0))
    # stretch texture space vertically -> long fissures
    mp = N('ShaderNodeMapping', (-1200, 0)); mp.inputs['Scale'].default_value = (1.0, 1.0, 0.06)
    L(tc.outputs['Object'], mp.inputs['Vector'])
    vor = N('ShaderNodeTexNoise', (-950, 150))
    vor.inputs['Scale'].default_value = 2.2
    vor.inputs['Detail'].default_value = 10.0
    vor.inputs['Roughness'].default_value = 0.62
    vor.inputs['Distortion'].default_value = 0.3
    L(mp.outputs[0], vor.inputs['Vector'])
    ridge = N('ShaderNodeMath', (-820, 150), operation='PINGPONG'); ridge.inputs[1].default_value = 0.5
    L(vor.outputs['Fac'], ridge.inputs[0])
    nz = N('ShaderNodeTexNoise', (-950, -150)); nz.inputs['Scale'].default_value = 6.0; nz.inputs['Detail'].default_value = 8.0
    L(mp.outputs[0], nz.inputs['Vector'])
    fis = N('ShaderNodeMapRange', (-700, 150)); fis.inputs['From Min'].default_value = 0.05; fis.inputs['From Max'].default_value = 0.45
    L(ridge.outputs[0], fis.inputs['Value'])
    h = N('ShaderNodeMath', (-500, 0), operation='MULTIPLY_ADD'); h.inputs[2].default_value = 0.0
    L(fis.outputs[0], h.inputs[0]); L(nz.outputs['Fac'], h.inputs[1])
    bump = N('ShaderNodeBump', (-250, -200)); bump.inputs['Strength'].default_value = 0.9; bump.inputs['Distance'].default_value = 0.06
    L(h.outputs[0], bump.inputs['Height'])
    ramp = N('ShaderNodeValToRGB', (-250, 200))
    ramp.color_ramp.elements[0].position = 0.0; ramp.color_ramp.elements[0].color = (0.018, 0.010, 0.007, 1)
    ramp.color_ramp.elements[1].position = 0.8; ramp.color_ramp.elements[1].color = (0.16, 0.085, 0.055, 1)
    L(h.outputs[0], ramp.inputs[0])
    bark = N('ShaderNodeBsdfPrincipled', (200, 200))
    bark.inputs['Roughness'].default_value = 0.85
    L(ramp.outputs[0], bark.inputs['Base Color']); L(bump.outputs[0], bark.inputs['Normal'])
    # wind-plastered snow on one side (+X-Y) and caught in fissure ridges
    geo = N('ShaderNodeNewGeometry', (-950, -500))
    dot = N('ShaderNodeVectorMath', (-700, -500), operation='DOT_PRODUCT'); dot.inputs[1].default_value = (0.8, -0.6, 0.15)
    L(geo.outputs['Normal'], dot.inputs[0])
    n2 = N('ShaderNodeTexNoise', (-950, -750)); n2.inputs['Scale'].default_value = 1.6; n2.inputs['Detail'].default_value = 6.0
    L(mp.outputs[0], n2.inputs['Vector'])
    s1 = N('ShaderNodeMath', (-500, -550), operation='MULTIPLY_ADD'); s1.inputs[2].default_value = -0.35
    L(dot.outputs['Value'], s1.inputs[0]); L(n2.outputs['Fac'], s1.inputs[1])
    s2 = N('ShaderNodeMath', (-300, -550), operation='ADD')
    L(s1.outputs[0], s2.inputs[0]); L(fis.outputs[0], s2.inputs[1])
    mask = N('ShaderNodeMapRange', (-100, -550)); mask.inputs['From Min'].default_value = 1.15; mask.inputs['From Max'].default_value = 1.3
    L(s2.outputs[0], mask.inputs['Value'])
    snow = N('ShaderNodeBsdfPrincipled', (200, -300))
    snow.inputs['Base Color'].default_value = (0.88, 0.91, 0.96, 1)
    snow.inputs['Roughness'].default_value = 0.6
    snow.inputs['Subsurface Weight'].default_value = 0.6
    snow.inputs['Subsurface Radius'].default_value = (0.35, 0.55, 1.0)
    snow.inputs['Subsurface Scale'].default_value = 0.01
    mix = N('ShaderNodeMixShader', (900, 0))
    L(mask.outputs[0], mix.inputs[0]); L(bark.outputs[0], mix.inputs[1]); L(snow.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs['Surface'])
    return m


def mat_foliage():
    m = bpy.data.materials.new("Foliage")
    nt = m.node_tree; nt.nodes.clear(); N = lambda *a, **k: lib.node(nt, *a, **k); L = lambda a, b: lib.link(nt, a, b)
    out = N('ShaderNodeOutputMaterial', (1000, 0))
    tc = N('ShaderNodeTexCoord', (-1000, 0))
    nz = N('ShaderNodeTexNoise', (-700, 0)); nz.inputs['Scale'].default_value = 90.0; nz.inputs['Detail'].default_value = 3.0
    L(tc.outputs['Object'], nz.inputs['Vector'])
    nc = N('ShaderNodeTexNoise', (-700, 300)); nc.inputs['Scale'].default_value = 2.0
    L(tc.outputs['Object'], nc.inputs['Vector'])
    ramp = N('ShaderNodeValToRGB', (-400, 300))
    ramp.color_ramp.elements[0].color = (0.010, 0.022, 0.012, 1)
    ramp.color_ramp.elements[1].color = (0.030, 0.060, 0.030, 1)
    L(nc.outputs['Fac'], ramp.inputs[0])
    bump = N('ShaderNodeBump', (-400, -100)); bump.inputs['Strength'].default_value = 0.8; bump.inputs['Distance'].default_value = 0.02
    L(nz.outputs['Fac'], bump.inputs['Height'])
    p = N('ShaderNodeBsdfPrincipled', (0, 100))
    p.inputs['Roughness'].default_value = 0.55
    p.inputs['Specular IOR Level'].default_value = 0.3
    L(ramp.outputs[0], p.inputs['Base Color']); L(bump.outputs[0], p.inputs['Normal'])
    tr = N('ShaderNodeBsdfTranslucent', (0, -200)); tr.inputs['Color'].default_value = (0.05, 0.12, 0.03, 1)
    mix = N('ShaderNodeMixShader', (500, 0)); mix.inputs[0].default_value = 0.25
    L(p.outputs[0], mix.inputs[1]); L(tr.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs['Surface'])
    return m


# ---------------------------------------------------------------------------
# geometry builders
# ---------------------------------------------------------------------------

def sphere_template(nu=12, nv=7):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=nu, v_segments=nv, radius=1.0)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    v = np.array([x.co[:] for x in bm.verts], np.float32)
    f = np.array([[l.vert.index for l in fc.loops] for fc in bm.faces], np.int32)
    bm.free()
    return v, f


SPH_V, SPH_F = sphere_template()


class MeshAcc:
    def __init__(self):
        self.v = []; self.f = []; self.n = 0

    def add(self, v, f):
        self.v.append(v); self.f.append(f + self.n); self.n += len(v)

    def build(self, name, smooth=True):
        return lib.mesh_from_numpy(name, np.concatenate(self.v), np.concatenate(self.f), smooth)


def blob(center, axes, rot, rng, rough=0.25, freq=1.5, lift_top=0.0):
    """Noisy ellipsoid: axes=(a,b,c), rot = 3x3 matrix."""
    v = SPH_V.copy()
    off = rng.uniform(-100, 100, 3)
    d = np.array([noise.noise(Vector(p * freq + off)) for p in v], np.float32)
    v = v * (1.0 + rough * d)[:, None]
    if lift_top:
        v[:, 2] = np.where(v[:, 2] > 0, v[:, 2] * (1 + lift_top), v[:, 2])
    v = v * np.asarray(axes, np.float32)
    v = v @ np.asarray(rot, np.float32).T + np.asarray(center, np.float32)
    return v, SPH_F


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def tube(path, radii, nseg=8):
    """Tube along polyline path (N,3) with radii (N,)."""
    path = np.asarray(path, np.float32); n = len(path)
    t = np.gradient(path, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    up = np.array([0, 0, 1], np.float32)
    verts = []
    for i in range(n):
        a = np.cross(t[i], up)
        if np.linalg.norm(a) < 1e-4:
            a = np.array([1, 0, 0], np.float32)
        a /= np.linalg.norm(a); b = np.cross(a, t[i])
        for k in range(nseg):
            th = 2 * math.pi * k / nseg
            verts.append(path[i] + radii[i] * (math.cos(th) * a + math.sin(th) * b))
    faces = lib.grid_faces(nseg, n, wrap_u=True)
    # triangulate quads
    tri = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    return np.array(verts, np.float32), tri


def frond(p, R, ls, rng):
    """Fishbone fir spray: a rachis with flat needle-brush twigs on both sides.
    Local frame: x along the spray, y sideways, z up; R rotates into branch space."""
    vs, fs = [], []
    n_tw = max(7, int(ls / 0.05))
    droop = rng.uniform(0.06, 0.14) * ls
    def rach(x):
        return np.array([x, 0.0, -droop * (x / ls) ** 2], np.float32)
    # rachis as a narrow strip
    xs = np.linspace(0, ls, 6)
    for i, x in enumerate(xs):
        c = rach(x); w = 0.025 * (1 - 0.7 * x / ls)
        vs += [c + (0, -w, 0), c + (0, w, 0)]
    for i in range(5):
        fs.append([2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1])
    for k in range(n_tw):
        u = (k + 0.5) / n_tw
        x0 = u * ls
        tl = (0.32 * ls * (1 - u) ** 0.6 + 0.05) * rng.uniform(0.75, 1.2)
        for sd in (-1, 1):
            ang = math.radians(rng.uniform(45, 65))
            dirv = np.array([math.cos(ang), sd * math.sin(ang), -0.25], np.float32)
            base = rach(x0)
            nb = 4
            idx0 = len(vs)
            for j in range(nb):
                v = j / (nb - 1)
                c = base + dirv * tl * v + np.array([0, 0, -0.18 * tl * v * v], np.float32)
                hw = (0.05 + 0.025 * rng.random()) * (1 - 0.55 * v) + 0.008   # needle span
                perp = np.array([-dirv[1], dirv[0], 0], np.float32)
                perp /= np.linalg.norm(perp)
                vs += [c - perp * hw, c + perp * hw + np.array([0, 0, 0.008], np.float32)]
            for j in range(nb - 1):
                a0 = idx0 + 2 * j
                fs.append([a0, a0 + 2, a0 + 3, a0 + 1])
    v = np.array(vs, np.float32) @ np.asarray(R, np.float32).T + np.asarray(p, np.float32)
    q = np.array(fs, np.int32)
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return v, tri, droop


def build_branch(L, seed, foliage_mat, snow_mat, coll, name):
    """Fir/spruce limb growing along +X, with fan-shaped sprays and snow pillows."""
    rng = np.random.default_rng(seed)
    wood, fol, snw = MeshAcc(), MeshAcc(), MeshAcc()
    ns = 24
    s = np.linspace(0, 1, ns)
    droop = 0.10 + 0.04 * rng.random()
    zc = L * (0.10 * s - droop * s ** 2)
    yc = L * 0.04 * np.sin(s * 3 + rng.random() * 6)
    path = np.stack([s * L, yc, zc], 1)
    r0 = 0.05 + 0.012 * L
    wood.add(*tube(path, r0 * (1 - 0.85 * s) + 0.008, 7))
    # sprays
    step = 0.28 + 0.03 * L
    x = 0.12 * L
    side = 1
    while x < L * 0.98:
        u = x / L
        p = np.array([x, np.interp(u, s, yc), np.interp(u, s, zc)], np.float32)
        ls = (0.45 + 0.30 * L * (1 - u) ** 0.8) * rng.uniform(0.75, 1.15)
        ang = side * math.radians(rng.uniform(40, 65))
        # spray direction in the horizontal plane, drooping slightly
        R = rot_z(ang) @ rot_y(math.radians(rng.uniform(4, 14)))
        c = p + R @ np.array([ls * 0.5, 0, 0], np.float32)
        th = 0.06 + 0.02 * ls
        # a fishbone spray of needle brushes
        fv, ff, dr = frond(p, R, ls, rng)
        fol.add(fv, ff)
        # snow resting on the spray: a chain of irregular clumps on top of the twigs
        if rng.random() < 0.95:
            nc = max(2, int(ls / 0.35))
            for q in range(nc):
                xq = ls * (0.12 + 0.8 * (q + rng.uniform(-0.3, 0.3)) / nc)
                cq = p + R @ np.array([xq, rng.uniform(-0.05, 0.05) * ls, -dr * (xq / ls) ** 2 + 0.06], np.float32)
                sz = ls * rng.uniform(0.07, 0.12)
                snw.add(*blob(cq, (sz * rng.uniform(1.2, 2.0), sz * rng.uniform(0.7, 1.1), sz * rng.uniform(0.6, 1.0)),
                              R @ rot_z(rng.uniform(-0.6, 0.6)), rng, rough=0.5, freq=2.5, lift_top=0.4))
        x += step * rng.uniform(0.7, 1.2)
        side = -side
    # terminal spray
    p = path[-1]
    fv, ff, _ = frond(p, np.eye(3), 0.7, rng)
    fol.add(fv, ff)
    snw.add(*blob(p + np.array([0.25, 0, 0.07]), (0.5, 0.2, 0.12), np.eye(3), rng, 0.3, 2.5))
    # snow along limb top (near trunk where there are no sprays)
    for u in np.linspace(0.02, 0.2, 4):
        pp = np.array([u * L, np.interp(u, s, yc), np.interp(u, s, zc) + r0 * 0.9], np.float32)
        snw.add(*blob(pp, (0.12 * L * 0.5, r0 * 1.3, r0 * 0.9), np.eye(3), rng, 0.25, 3.0))
    me = MeshAcc()
    parts = [(wood, 0), (fol, 1), (snw, 2)]
    allv, allf, mi = [], [], []
    off = 0
    for acc, idx in parts:
        v = np.concatenate(acc.v); f = np.concatenate(acc.f)
        allv.append(v); allf.append(f + off); mi.append(np.full(len(f), idx, np.int32)); off += len(v)
    mesh = lib.mesh_from_numpy(name, np.concatenate(allv), np.concatenate(allf))
    for mat in (BARK, foliage_mat, snow_mat):
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", np.concatenate(mi))
    return lib.new_object(name, mesh, coll)


def build_trunk(H, R0, seed, name, coll):
    rng = np.random.default_rng(seed)
    nth, nz = 44, 150
    zs = np.concatenate([np.linspace(-1.5, 6, 40), np.linspace(6.2, H, nz - 40)])
    th = np.linspace(0, 2 * math.pi, nth, endpoint=False)
    TH, Z = np.meshgrid(th, zs)
    zn = np.clip(Z / H, 0, 1)
    R = R0 * (1 - 0.95 * zn ** 0.85) + 0.03
    phase = rng.random() * 6.28
    lobes = 1 + 0.35 * np.exp(-np.maximum(Z, 0) / 2.2) * (0.5 + 0.5 * np.cos(5 * TH + phase))
    flare = 1 + 0.45 * np.exp(-np.maximum(Z, 0) / 3.0)
    R = R * lobes * flare
    off = rng.uniform(-50, 50, 3)
    d = np.empty_like(R)
    for i in range(nz):
        for j in range(nth):
            p = Vector((math.cos(th[j]) * 3.0 + off[0], math.sin(th[j]) * 3.0 + off[1], zs[i] / 7.0 + off[2]))
            q = Vector((math.cos(th[j]) * 11 + off[1], math.sin(th[j]) * 11, zs[i] / 1.8))
            d[i, j] = 0.06 * noise.noise(p) + 0.025 * noise.noise(q)
    R = R * (1 + d)
    lean = rng.uniform(-0.004, 0.004, 2)
    X = R * np.cos(TH) + lean[0] * Z
    Y = R * np.sin(TH) + lean[1] * Z
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    f = lib.grid_faces(nth, nz, wrap_u=True)
    me = lib.mesh_from_numpy(name, v, f)
    me.materials.append(BARK)
    return lib.new_object(name, me, coll)


def branch_points(H, rng, proto_lengths, crown=(0.40, 0.48), width=0.095):
    zb0 = H * rng.uniform(*crown)
    n = int(H * 1.25)
    pos, rot, scl, idx = [], [], [], []
    for i in range(n):
        u = i / (n - 1)
        z = zb0 + (H * 0.985 - zb0) * u ** 0.92
        az = i * math.radians(137.5) + rng.uniform(-0.3, 0.3)
        Lb = (0.5 + H * width * (1 - u) ** 0.8) * rng.uniform(0.8, 1.1)
        if rng.random() < 0.12 and u < 0.6:      # missing / broken branches
            continue
        k = int(np.argmin(np.abs(np.array(proto_lengths) - Lb)))
        sc = Lb / proto_lengths[k]
        Rz = (0.95 * 1 * (1 - 0.95 * (z / H) ** 0.85) + 0.03)
        pos.append((math.cos(az) * Rz * 0.6, math.sin(az) * Rz * 0.6, z))
        tilt = math.radians(rng.uniform(-8, 6) - 6 * u)   # lower limbs droop more under snow
        rot.append((0.0, -tilt, az))
        scl.append((sc, sc, sc))
        idx.append(k)
    return pos, rot, scl, idx


def make_tree_library(nvar=6, H=(70, 92), R0=(1.6, 2.4), crown=(0.40, 0.48), width=0.095,
                      seed=3, prefix=""):
    """Creates the excluded `_library` collection with branch prototypes and
    `nvar` tree variants (child collections T0..Tn). Returns (trees_coll, nvar)."""
    global BARK
    if "Bark" not in bpy.data.materials:
        BARK = mat_bark()
        mat_foliage()
        snow_tree = lib.mat_snow("SnowTree", sparkle=False)
        snow_tree.node_tree.nodes['Principled BSDF'].inputs['Subsurface Scale'].default_value = 0.015
    BARK = bpy.data.materials["Bark"]
    FOL = bpy.data.materials["Foliage"]
    SNOW_TREE = bpy.data.materials["SnowTree"]
    lib_coll = bpy.data.collections.get("_library") or lib.new_collection("_library", exclude=True)
    bcoll = bpy.data.collections.get("Branches")
    proto_lengths = [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 8.4]
    if bcoll is None:
        bcoll = lib.new_collection("Branches", lib_coll)
        for i, Lb in enumerate(proto_lengths):
            build_branch(Lb, 100 + i, FOL, SNOW_TREE, bcoll, f"B{i}")
    tcoll = lib.new_collection(prefix + "Trees", lib_coll)
    rng = np.random.default_rng(seed)
    for t in range(nvar):
        h = rng.uniform(*H)
        r0 = rng.uniform(*R0)
        vc = lib.new_collection(f"{prefix}T{t}", tcoll)
        build_trunk(h, r0, 10 + t + seed * 100, f"{prefix}Trunk{t}", vc)
        bp = branch_points(h, rng, proto_lengths, crown, width)
        pos = [(x * r0, y * r0, z) for x, y, z in bp[0]]
        lib.scatter_object(f"{prefix}Crown{t}", bcoll, pos, *bp[1:], parent_coll=vc)
    return tcoll, nvar


def build_ground(mat, n=300, extent=220.0):
    """Snow floor: grid that is dense near the camera, with soft drifts,
    wind ripples and hollows (tree wells) around the trunk bases."""
    u = np.linspace(-1, 1, n)
    g = np.sign(u) * np.abs(u) ** 2.2 * extent
    X, Y = np.meshgrid(g, g)
    Z = np.zeros_like(X)
    for i in range(n):
        for j in range(n):
            x, y = X[i, j], Y[i, j]
            Z[i, j] = (0.6 * noise.noise(Vector((x / 25, y / 25, 0.3)))
                       + 0.18 * noise.noise(Vector((x / 5.5, y / 7, 4.3)))
                       + 0.035 * noise.noise(Vector((x / 0.9, y / 2.4, 9.1))))
    Z += 0.0025 * np.sqrt(X ** 2 + Y ** 2)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    me = lib.mesh_from_numpy("Ground", v, lib.grid_faces(n, n))
    me.materials.append(mat)
    g = lib.new_object("Ground", me)
    sub = g.modifiers.new("sub", 'SUBSURF'); sub.levels = 0; sub.render_levels = 1
    return g


def build():
    sc = lib.reset()
    rnd = random.Random(7)
    SNOW = lib.mat_snow("Snow", sparkle=True)
    tcoll, nvar = make_tree_library()

    # ---------------- forest layout (poisson disc) ----------------
    pts = []
    ring = [(15.0, 15), (18.5, 62), (14.5, 112), (19.0, 160), (16.0, 208), (20.0, 255), (15.5, 300), (18.0, 342)]
    for r, a in ring:
        a = math.radians(a)
        pts.append((r * math.cos(a), r * math.sin(a)))
    tries = 0
    while len(pts) < 260 and tries < 40000:
        tries += 1
        r = 24 + 140 * math.sqrt(rnd.random())
        a = rnd.random() * 2 * math.pi
        p = (r * math.cos(a), r * math.sin(a))
        md = 7.5 + 0.03 * r
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > md * md for q in pts):
            pts.append(p)
    pos = [(x, y, -0.2) for x, y in pts]
    rot = [(rnd.uniform(-0.01, 0.01), rnd.uniform(-0.01, 0.01), rnd.uniform(0, 6.28)) for _ in pts]
    scl = []
    for i in range(len(pts)):
        s = rnd.uniform(0.85, 1.12)
        scl.append((s, s, s))
    idx = [rnd.randrange(nvar) for _ in pts]
    lib.scatter_object("Forest", tcoll, pos, rot, scl, idx)

    # saplings: small scaled-down trees
    spos, srot, sscl, sidx = [], [], [], []
    for i in range(70):
        r = 6 + 60 * math.sqrt(rnd.random()); a = rnd.random() * 6.28
        p = (r * math.cos(a), r * math.sin(a))
        if min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in pts) < 16:
            continue
        if abs(a - math.pi / 2) < 0.25 and r < 12:
            continue
        s = rnd.uniform(0.06, 0.14)
        spos.append((p[0], p[1], -0.6)); srot.append((0, 0, rnd.uniform(0, 6.28))); sscl.append((s, s, s * 1.1)); sidx.append(rnd.randrange(nvar))
    lib.scatter_object("Saplings", tcoll, spos, srot, sscl, sidx)

    # ---------------- ground ----------------
    build_ground(SNOW)

    # ---------------- atmosphere / light ----------------
    lib.setup_sky(sc, SUN_ELEV, SUN_ROT, strength=SKY_STRENGTH, sun_disc=False)
    sun = lib.sun_lamp(sc, SUN_ELEV, SUN_ROT, strength=SUN_STRENGTH, angle_deg=0.6)
    air = lib.mat_volume("Air", density=0.007, anisotropy=0.72, height_falloff=0.018, noise_amount=0.5, noise_scale=0.03)
    lib.volume_box("AirVolume", (420, 420, 160), (0, 0, 78), air)

    flake = lib.mat_flake()
    lib.snowfall("SnowFar", 160000, (-30, -30, -1), (30, 30, 59), fall_speed=0.85, mat=flake, seed=11)
    lib.snowfall("SnowNear", 24000, (-7, -7, -1), (7, 7, 15), fall_speed=0.8, mat=flake, seed=23,
                 radius=(0.002, 0.006))

    # ---------------- camera ----------------
    cam = lib.make_camera(sc, lens=16.0, fstop=2.8, focus=8.0)
    total = int(DURATION * FPS)
    ss = lib.smoothstep

    def cam_at(f):
        t = (f - 1) / FPS
        pitch = 84.0 * ss((t - 2.0) / 13.5)
        yaw = -38.0 * ss(t / (DURATION - 1.0))
        z = 1.6 + 7.5 * ss(t / (DURATION - 1.0))
        fwd = 0.6 * ss(t / 8.0)
        loc = Vector((-math.sin(math.radians(yaw)) * fwd, math.cos(math.radians(yaw)) * fwd, z))
        rot = (math.radians(90 + min(pitch, 89.9)), 0.0, math.radians(yaw))
        sun_k = 0.30 + 0.70 * ss((t - 4.0) / 11.0)
        return loc, rot, {(sun.data, 'energy'): SUN_STRENGTH * sun_k}

    lib.keyframe_camera(cam, range(1, total + 1), cam_at)
    return sc, total


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/forest")
    ap.add_argument("--frames", default="1")
    ap.add_argument("--res", default="540x960")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--blend", default="")
    ap.add_argument("--glare", type=float, default=0.25)
    ap.add_argument("--exposure", type=float, default=1.0)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    sc, total = build()
    w, h = map(int, a.res.split("x"))
    lib.setup_render(sc, (w, h), a.samples, FPS, (1, total))
    sc.cycles.film_exposure = a.exposure
    if a.glare > 0:
        lib.add_glare(sc, strength=a.glare)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=a.blend, compress=True)
    import time
    for f in [int(x) for x in a.frames.split(",") if x]:
        sc.frame_set(f)
        sc.render.filepath = f"{a.out}_{f:04d}.png"
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"FRAME {f} {time.time() - t0:.1f}s", flush=True)
