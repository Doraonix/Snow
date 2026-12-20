"""Shared helpers for the snow scenes (Blender 5.3, Cycles).

Everything is procedural: meshes are generated with numpy / mathutils.noise,
materials are node trees, no external textures are used.
"""
import math
import random

import bpy
import numpy as np
from mathutils import Vector, Euler, noise

# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    return sc


def link(nt, a, b):
    nt.links.new(a, b)


def node(nt, kind, loc=(0, 0), **props):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        setattr(n, k, v)
    return n


def mesh_from_numpy(name, verts, faces, smooth=True):
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    nper = faces.shape[1]
    me.loops.add(len(faces) * nper)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, len(faces) * nper, nper, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate()
    if smooth:
        me.shade_smooth()
    return me


def new_object(name, data, coll=None):
    ob = bpy.data.objects.new(name, data)
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def new_collection(name, parent=None, exclude=False):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    if exclude:
        lc = find_layer_collection(bpy.context.view_layer.layer_collection, name)
        lc.exclude = True
    return c


def find_layer_collection(lc, name):
    if lc.name == name:
        return lc
    for c in lc.children:
        r = find_layer_collection(c, name)
        if r:
            return r
    return None


def grid_faces(nu, nv, wrap_u=False):
    """Quad faces for a (nv rows) x (nu cols) vertex grid, row-major."""
    cols = nu if wrap_u else nu - 1
    i, j = np.meshgrid(np.arange(cols), np.arange(nv - 1))
    i = i.ravel(); j = j.ravel()
    a = j * nu + i
    b = j * nu + (i + 1) % nu
    c = (j + 1) * nu + (i + 1) % nu
    d = (j + 1) * nu + i
    return np.stack([a, b, c, d], axis=1)


def fbm(p, octaves=4, lac=2.0, gain=0.5):
    """mathutils fractal noise in [-1,1]-ish"""
    return noise.fractal(Vector(p), 1.0 - gain, lac, octaves, noise_basis='PERLIN_NEW')


def vnoise_array(P, scale=1.0, octaves=1, basis='PERLIN_NEW'):
    """Vectorised-ish noise over an (N,3) array (python loop, C noise)."""
    out = np.empty(len(P), dtype=np.float32)
    if octaves == 1:
        for k, p in enumerate(P * scale):
            out[k] = noise.noise(Vector(p), noise_basis=basis)
    else:
        for k, p in enumerate(P * scale):
            out[k] = noise.fractal(Vector(p), 0.5, 2.0, octaves, noise_basis=basis)
    return out


# ---------------------------------------------------------------------------
# render / colour settings
# ---------------------------------------------------------------------------

def setup_render(sc, res=(1080, 1920), samples=256, fps=24, frames=(1, 240),
                 motion_blur=True, adaptive=0.02, look='AgX - Medium High Contrast'):
    r = sc.render
    r.resolution_x, r.resolution_y = res
    r.resolution_percentage = 100
    r.fps = fps
    sc.frame_start, sc.frame_end = frames
    r.use_motion_blur = motion_blur
    r.motion_blur_shutter = 0.5          # 180 degree shutter
    c = sc.cycles
    c.device = 'CPU'
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = adaptive
    c.adaptive_min_samples = max(16, samples // 8)
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.denoising_prefilter = 'ACCURATE'
    c.denoising_quality = 'HIGH'
    c.seed = 0
    c.use_animated_seed = False          # fixed seed: steadier denoised animation
    c.max_bounces = 8
    c.diffuse_bounces = 3
    c.glossy_bounces = 3
    c.transmission_bounces = 8
    c.volume_bounces = 1
    c.transparent_max_bounces = 16
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 8.0
    c.use_light_tree = True
    c.film_exposure = 1.0
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = look
    r.film_transparent = False
    try:
        c.volume_biased = False
    except Exception:
        pass
    r.use_persistent_data = True


def setup_sky(sc, sun_elev_deg=45, sun_rot_deg=0, strength=1.0, sky_type='MULTIPLE_SCATTERING',
              sun_disc=True, air=1.0, aerosol=1.0, ozone=1.0, altitude=500.0):
    w = bpy.data.worlds.new("Sky")
    sc.world = w
    nt = w.node_tree
    nt.nodes.clear()
    sky = node(nt, 'ShaderNodeTexSky', (-400, 0))
    sky.sky_type = sky_type
    sky.sun_disc = sun_disc
    sky.sun_elevation = math.radians(sun_elev_deg)
    sky.sun_rotation = math.radians(sun_rot_deg)
    sky.altitude = altitude
    sky.air_density = air
    sky.aerosol_density = aerosol
    sky.ozone_density = ozone
    bg = node(nt, 'ShaderNodeBackground', (-150, 0))
    bg.inputs['Strength'].default_value = strength
    out = node(nt, 'ShaderNodeOutputWorld', (100, 0))
    link(nt, sky.outputs[0], bg.inputs[0])
    link(nt, bg.outputs[0], out.inputs[0])
    return w, sky, bg


def sun_lamp(sc, elev_deg, rot_deg, strength=4.0, angle_deg=0.53, color=(1.0, 0.96, 0.9)):
    """Sun lamp aligned with the sky texture's sun (sky rotation convention)."""
    ld = bpy.data.lights.new("Sun", 'SUN')
    ld.energy = strength
    ld.angle = math.radians(angle_deg)
    ld.color = color
    ob = new_object("Sun", ld)
    d = sky_sun_dir(elev_deg, rot_deg)
    ob.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    return ob


def sky_sun_dir(elev_deg, rot_deg):
    """Unit vector towards the sun of Blender's sky texture (measured empirically
    with a panorama render: rotation is measured from +Y towards +X)."""
    e = math.radians(elev_deg); a = math.radians(rot_deg)
    return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------

def mat_snow(name="Snow", sparkle=True, sparkle_scale=320.0, blue_shadow=True):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = node(nt, 'ShaderNodeOutputMaterial', (900, 0))
    p = node(nt, 'ShaderNodeBsdfPrincipled', (300, 0))
    p.inputs['Base Color'].default_value = (0.90, 0.93, 0.97, 1)
    p.inputs['Roughness'].default_value = 0.55
    p.inputs['IOR'].default_value = 1.31
    p.inputs['Subsurface Weight'].default_value = 1.0
    # blue travels further in snow than red -> bluish glow in thin / shadowed parts
    p.inputs['Subsurface Radius'].default_value = (0.35, 0.55, 1.0)
    p.inputs['Subsurface Scale'].default_value = 0.04
    p.inputs['Specular IOR Level'].default_value = 0.45
    p.subsurface_method = 'RANDOM_WALK'
    tc = node(nt, 'ShaderNodeTexCoord', (-900, 0))
    # grain bump
    n1 = node(nt, 'ShaderNodeTexNoise', (-600, -250))
    n1.inputs['Scale'].default_value = 180.0
    n1.inputs['Detail'].default_value = 4.0
    n1.inputs['Roughness'].default_value = 0.7
    n2 = node(nt, 'ShaderNodeTexNoise', (-600, -500))
    n2.inputs['Scale'].default_value = 2.5
    n2.inputs['Detail'].default_value = 6.0
    link(nt, tc.outputs['Object'], n1.inputs['Vector'])
    link(nt, tc.outputs['Object'], n2.inputs['Vector'])
    b1 = node(nt, 'ShaderNodeBump', (-250, -300))
    b1.inputs['Strength'].default_value = 0.25
    b1.inputs['Distance'].default_value = 0.002
    b2 = node(nt, 'ShaderNodeBump', (0, -400))
    b2.inputs['Strength'].default_value = 0.35
    b2.inputs['Distance'].default_value = 0.05
    link(nt, n1.outputs['Fac'], b1.inputs['Height'])
    link(nt, n2.outputs['Fac'], b2.inputs['Height'])
    link(nt, b1.outputs['Normal'], b2.inputs['Normal'])
    link(nt, b2.outputs['Normal'], p.inputs['Normal'])
    shader = p.outputs[0]
    if sparkle:
        # Ice-crystal glints: sparse voronoi cells get a random mirror facet
        vor = node(nt, 'ShaderNodeTexVoronoi', (-600, 300))
        vor.inputs['Scale'].default_value = sparkle_scale
        vor.inputs['Randomness'].default_value = 1.0
        link(nt, tc.outputs['Object'], vor.inputs['Vector'])
        sep = node(nt, 'ShaderNodeSeparateColor', (-400, 400))
        link(nt, vor.outputs['Color'], sep.inputs[0])
        gt = node(nt, 'ShaderNodeMath', (-200, 450), operation='GREATER_THAN')
        gt.inputs[1].default_value = 0.985
        link(nt, sep.outputs[0], gt.inputs[0])
        # random facet normal
        mp = node(nt, 'ShaderNodeMapRange', (-400, 200), data_type='FLOAT_VECTOR')
        link(nt, vor.outputs['Color'], mp.inputs['Vector'])
        mp.inputs[9].default_value = (-1, -1, -1)  # To Min vector
        mp.inputs[10].default_value = (1, 1, 1)    # To Max vector
        geo = node(nt, 'ShaderNodeNewGeometry', (-400, 0))
        add = node(nt, 'ShaderNodeVectorMath', (-200, 200), operation='MULTIPLY_ADD')
        add.inputs[1].default_value = (0.45, 0.45, 0.45)
        link(nt, mp.outputs['Vector'], add.inputs[0])
        link(nt, geo.outputs['Normal'], add.inputs[2])
        nrm = node(nt, 'ShaderNodeVectorMath', (0, 200), operation='NORMALIZE')
        link(nt, add.outputs[0], nrm.inputs[0])
        gl = node(nt, 'ShaderNodeBsdfGlossy', (300, 350))
        gl.inputs['Roughness'].default_value = 0.03
        gl.inputs['Color'].default_value = (1, 1, 1, 1)
        link(nt, nrm.outputs[0], gl.inputs['Normal'])
        fac = node(nt, 'ShaderNodeMath', (100, 500), operation='MULTIPLY')
        fac.inputs[1].default_value = 0.6
        link(nt, gt.outputs[0], fac.inputs[0])
        mix = node(nt, 'ShaderNodeMixShader', (650, 100))
        link(nt, fac.outputs[0], mix.inputs[0])
        link(nt, p.outputs[0], mix.inputs[1])
        link(nt, gl.outputs[0], mix.inputs[2])
        shader = mix.outputs[0]
    link(nt, shader, out.inputs['Surface'])
    return m


def mat_flake(name="Snowflake"):
    """Falling flakes: bright, slightly translucent so they glow when backlit."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = node(nt, 'ShaderNodeOutputMaterial', (600, 0))
    d = node(nt, 'ShaderNodeBsdfDiffuse', (0, 100))
    d.inputs['Color'].default_value = (0.92, 0.94, 0.97, 1)
    t = node(nt, 'ShaderNodeBsdfTranslucent', (0, -100))
    t.inputs['Color'].default_value = (0.95, 0.97, 1.0, 1)
    mx = node(nt, 'ShaderNodeMixShader', (300, 0))
    mx.inputs[0].default_value = 0.55
    link(nt, d.outputs[0], mx.inputs[1])
    link(nt, t.outputs[0], mx.inputs[2])
    link(nt, mx.outputs[0], out.inputs['Surface'])
    return m


def mat_volume(name="Air", density=0.006, anisotropy=0.75, color=(0.97, 0.98, 1.0),
               noise_amount=0.0, noise_scale=0.02, height_falloff=0.0):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = node(nt, 'ShaderNodeOutputMaterial', (600, 0))
    v = node(nt, 'ShaderNodeVolumePrincipled', (300, 0))
    v.inputs['Color'].default_value = (*color, 1)
    v.inputs['Density'].default_value = density
    v.inputs['Anisotropy'].default_value = anisotropy
    if noise_amount > 0 or height_falloff > 0:
        tc = node(nt, 'ShaderNodeTexCoord', (-800, 0))
        dens = None
        if noise_amount > 0:
            n = node(nt, 'ShaderNodeTexNoise', (-500, 0))
            n.inputs['Scale'].default_value = noise_scale
            n.inputs['Detail'].default_value = 3.0
            link(nt, tc.outputs['Object'], n.inputs['Vector'])
            mr = node(nt, 'ShaderNodeMapRange', (-250, 0))
            mr.inputs['From Min'].default_value = 0.3
            mr.inputs['From Max'].default_value = 0.75
            mr.inputs['To Min'].default_value = 1.0 - noise_amount
            mr.inputs['To Max'].default_value = 1.0 + noise_amount
            link(nt, n.outputs['Fac'], mr.inputs['Value'])
            dens = mr.outputs[0]
        mul = node(nt, 'ShaderNodeMath', (0, 0), operation='MULTIPLY')
        mul.inputs[1].default_value = density
        if dens is not None:
            link(nt, dens, mul.inputs[0])
        else:
            mul.inputs[0].default_value = 1.0
        last = mul.outputs[0]
        if height_falloff > 0:
            sep = node(nt, 'ShaderNodeSeparateXYZ', (-500, -300))
            link(nt, tc.outputs['Object'], sep.inputs[0])
            hm = node(nt, 'ShaderNodeMath', (-250, -300), operation='MULTIPLY')
            hm.inputs[1].default_value = -height_falloff
            link(nt, sep.outputs[2], hm.inputs[0])
            ex = node(nt, 'ShaderNodeMath', (0, -300), operation='EXPONENT')
            link(nt, hm.outputs[0], ex.inputs[0])
            mul2 = node(nt, 'ShaderNodeMath', (150, -100), operation='MULTIPLY')
            link(nt, last, mul2.inputs[0])
            link(nt, ex.outputs[0], mul2.inputs[1])
            last = mul2.outputs[0]
        link(nt, last, v.inputs['Density'])
    link(nt, v.outputs[0], out.inputs['Volume'])
    return m


def volume_box(name, size, center, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = size
    # bake transform so 'Object' texture coordinates are world metres
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    ob.data.materials.append(mat)
    ob.visible_shadow = True
    return ob


# ---------------------------------------------------------------------------
# geometry-nodes: generic instancer (points with rot/scale/index attributes)
# ---------------------------------------------------------------------------

def gn_instancer(name, collection):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi = node(ng, 'NodeGroupInput', (-800, 0))
    go = node(ng, 'NodeGroupOutput', (600, 0))
    ci = node(ng, 'GeometryNodeCollectionInfo', (-500, -200))
    ci.inputs['Collection'].default_value = collection
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True
    ci.transform_space = 'ORIGINAL'
    iop = node(ng, 'GeometryNodeInstanceOnPoints', (200, 0))
    iop.inputs['Pick Instance'].default_value = True
    a_rot = node(ng, 'GeometryNodeInputNamedAttribute', (-500, -450), data_type='FLOAT_VECTOR')
    a_rot.inputs['Name'].default_value = "rot"
    a_scl = node(ng, 'GeometryNodeInputNamedAttribute', (-500, -600), data_type='FLOAT_VECTOR')
    a_scl.inputs['Name'].default_value = "scl"
    a_idx = node(ng, 'GeometryNodeInputNamedAttribute', (-500, -750), data_type='INT')
    a_idx.inputs['Name'].default_value = "idx"
    e2r = node(ng, 'FunctionNodeEulerToRotation', (-250, -450))
    link(ng, a_rot.outputs['Attribute'], e2r.inputs[0])
    link(ng, gi.outputs[0], iop.inputs['Points'])
    link(ng, ci.outputs[0], iop.inputs['Instance'])
    link(ng, a_idx.outputs['Attribute'], iop.inputs['Instance Index'])
    link(ng, e2r.outputs[0], iop.inputs['Rotation'])
    link(ng, a_scl.outputs['Attribute'], iop.inputs['Scale'])
    link(ng, iop.outputs[0], go.inputs[0])
    return ng


def scatter_object(name, collection, pos, rot, scl, idx, parent_coll=None):
    pos = np.asarray(pos, np.float32)
    me = bpy.data.meshes.new(name + "_pts")
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", pos.ravel())
    for an, arr, typ, key in (("rot", rot, 'FLOAT_VECTOR', 'vector'),
                              ("scl", scl, 'FLOAT_VECTOR', 'vector'),
                              ("idx", idx, 'INT', 'value')):
        at = me.attributes.new(an, typ, 'POINT')
        at.data.foreach_set(key, np.asarray(arr, np.float32 if typ != 'INT' else np.int32).ravel())
    me.update()
    ob = new_object(name, me, parent_coll)
    mod = ob.modifiers.new("inst", 'NODES')
    mod.node_group = gn_instancer(name + "_GN", collection)
    return ob


# ---------------------------------------------------------------------------
# falling snow (point cloud, animated in geometry nodes, velocity for blur)
# ---------------------------------------------------------------------------

def snowfall(name, count, box_min, box_max, fall_speed=0.9, wind=(0.25, 0.1),
             radius=(0.002, 0.007), seed=1, mat=None, swirl=0.35):
    """Points in a box falling with wrap-around; stores `velocity` (m/s)."""
    ng = bpy.data.node_groups.new(name + "_GN", 'GeometryNodeTree')
    ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    go = node(ng, 'NodeGroupOutput', (2400, 0))
    pts = node(ng, 'GeometryNodePoints', (1400, 0))
    pts.inputs['Count'].default_value = count
    idn = node(ng, 'GeometryNodeInputIndex', (-1200, 0))

    def rnd(kind, lo, hi, s, loc):
        r = node(ng, 'FunctionNodeRandomValue', loc, data_type=kind)
        r.inputs['Min'].default_value = lo
        r.inputs['Max'].default_value = hi
        r.inputs['Seed'].default_value = s
        link(ng, idn.outputs[0], r.inputs['ID'])
        return r

    bmin = Vector(box_min); bmax = Vector(box_max); H = bmax.z - bmin.z
    p0 = rnd('FLOAT_VECTOR', bmin, bmax, seed, (-900, 300))
    spd = rnd('FLOAT', fall_speed * 0.7, fall_speed * 1.3, seed + 1, (-900, 0))
    ph = rnd('FLOAT', 0.0, 6.2832, seed + 2, (-900, -200))
    fr = rnd('FLOAT', 0.25, 0.8, seed + 3, (-900, -400))
    rad = rnd('FLOAT', radius[0], radius[1], seed + 4, (-900, -600))
    # bias radius distribution to small flakes: r = lo + (hi-lo)*u^2
    st = node(ng, 'GeometryNodeInputSceneTime', (-1200, -300))
    sep = node(ng, 'ShaderNodeSeparateXYZ', (-650, 300))
    link(ng, p0.outputs['Value'], sep.inputs[0])

    def math(op, a, b, loc, c=None):
        m = node(ng, 'ShaderNodeMath', loc, operation=op)
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                link(ng, v, m.inputs[i])
        return m.outputs[0]

    t = st.outputs['Seconds']
    # z = zmin + mod(z0 - zmin - v t, H)
    zt = math('MULTIPLY', spd.outputs['Value'], t, (-400, 100))
    z1 = math('SUBTRACT', sep.outputs[2], zt, (-200, 100))
    z2 = math('SUBTRACT', z1, bmin.z, (0, 100))
    z3 = math('FLOORED_MODULO', z2, H, (200, 100))
    z = math('ADD', z3, bmin.z, (400, 100))
    # swirl: x += wx t + A sin(w t + ph) ; y similar with cos
    wt = math('MULTIPLY', fr.outputs['Value'], t, (-400, -200))
    ang = math('ADD', wt, ph.outputs['Value'], (-200, -200))
    sn = math('SINE', ang, None, (0, -200))
    cs = math('COSINE', ang, None, (0, -350))
    W = Vector((bmax.x - bmin.x, bmax.y - bmin.y))
    x_lin = math('MULTIPLY', t, wind[0], (-200, 450))
    y_lin = math('MULTIPLY', t, wind[1], (-200, 600))
    x1 = math('ADD', sep.outputs[0], x_lin, (0, 450))
    y1 = math('ADD', sep.outputs[1], y_lin, (0, 600))
    x2 = math('MULTIPLY_ADD', sn, swirl, (200, 450), c=x1)
    y2 = math('MULTIPLY_ADD', cs, swirl, (200, 600), c=y1)
    # wrap x,y into the box too
    x3 = math('ADD', math('FLOORED_MODULO', math('SUBTRACT', x2, bmin.x, (400, 450)), W.x, (600, 450)), bmin.x, (800, 450))
    y3 = math('ADD', math('FLOORED_MODULO', math('SUBTRACT', y2, bmin.y, (400, 600)), W.y, (600, 600)), bmin.y, (800, 600))
    pos = node(ng, 'ShaderNodeCombineXYZ', (1000, 300))
    link(ng, x3, pos.inputs[0]); link(ng, y3, pos.inputs[1]); link(ng, z, pos.inputs[2])
    # velocity (m/s): d/dt
    vx = math('MULTIPLY_ADD', math('MULTIPLY', cs, fr.outputs['Value'], (400, -500)), swirl, (600, -500), c=wind[0])
    vys = math('MULTIPLY', sn, fr.outputs['Value'], (400, -650))
    vy = math('MULTIPLY_ADD', vys, -swirl, (600, -650), c=wind[1])
    vz = math('MULTIPLY', spd.outputs['Value'], -1.0, (600, -800))
    vel = node(ng, 'ShaderNodeCombineXYZ', (1000, -500))
    link(ng, vx, vel.inputs[0]); link(ng, vy, vel.inputs[1]); link(ng, vz, vel.inputs[2])
    link(ng, pos.outputs[0], pts.inputs['Position'])
    link(ng, rad.outputs['Value'], pts.inputs['Radius'])
    stv = node(ng, 'GeometryNodeStoreNamedAttribute', (1700, 0), data_type='FLOAT_VECTOR', domain='POINT')
    stv.inputs['Name'].default_value = "velocity"
    link(ng, pts.outputs[0], stv.inputs['Geometry'])
    link(ng, vel.outputs[0], stv.inputs['Value'])
    sm = node(ng, 'GeometryNodeSetMaterial', (2000, 0))
    if mat:
        sm.inputs['Material'].default_value = mat
    link(ng, stv.outputs[0], sm.inputs['Geometry'])
    link(ng, sm.outputs[0], go.inputs[0])

    me = bpy.data.meshes.new(name)
    ob = new_object(name, me)
    mod = ob.modifiers.new("snow", 'NODES')
    mod.node_group = ng
    return ob


# ---------------------------------------------------------------------------
# camera
# ---------------------------------------------------------------------------

def make_camera(sc, lens=18.0, sensor=36.0, fstop=2.8, focus=6.0):
    cd = bpy.data.cameras.new("Camera")
    cd.lens = lens
    cd.sensor_width = sensor
    cd.sensor_fit = 'AUTO'
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = fstop
    cd.dof.focus_distance = focus
    cd.dof.aperture_blades = 7
    cd.dof.aperture_rotation = math.radians(10)
    cd.clip_start = 0.05
    cd.clip_end = 3000
    ob = new_object("Camera", cd)
    sc.camera = ob
    return ob


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (x * 6 - 15) + 10)   # smootherstep (C2 continuous)


def keyframe_camera(cam, frames, func):
    """func(frame) -> (location, euler, extra dict). Keyframes every frame so the
    motion is exactly our analytic ease curve (no Bezier overshoot)."""
    for f in frames:
        loc, rot, extra = func(f)
        cam.location = loc
        cam.rotation_euler = rot
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
        for k, v in (extra or {}).items():
            obj, attr = k
            setattr(obj, attr, v)
            obj.keyframe_insert(attr, frame=f)
    for fc in cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, 'fcurves') else []:
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'


def add_glare(sc, strength=0.25, threshold=1.2, size=0.7, kind='Bloom'):
    """Subtle lens bloom around the brightest sky / sun areas (compositor)."""
    ng = bpy.data.node_groups.new("Comp", 'CompositorNodeTree')
    ng.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
    rl = node(ng, 'CompositorNodeRLayers', (-400, 0))
    g = node(ng, 'CompositorNodeGlare', (0, 0))
    g.inputs['Type'].default_value = kind
    g.inputs['Threshold'].default_value = threshold
    g.inputs['Strength'].default_value = strength
    g.inputs['Size'].default_value = size
    out = node(ng, 'NodeGroupOutput', (300, 0))
    link(ng, rl.outputs['Image'], g.inputs['Image'])
    link(ng, g.outputs[0], out.inputs[0])
    sc.compositing_node_group = ng
    return g
