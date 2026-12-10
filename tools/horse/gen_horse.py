#!/usr/bin/env python3
"""Procedural bay horse generator for the Three.js demo.

Everything in models/horse-bay.glb — mesh, textures, rig and animation clips —
is produced by this script.  Existing assets (e.g. the vinish.dev horse pack)
were used only as an anatomical reference while tuning proportions.

Stages (run in order, each reads/writes a .blend in work/):

    model    loft anatomical surfaces -> voxel remesh -> smooth -> decimate -> UV
    mats     position-based masks + procedural PBR shading -> bake textures
    rig      armature + skinning
    anim     procedural gait clips: Idle, Walk, Trot, Gallop, Graze, Rear
    export   write the final GLB into the repo
    render   look-dev renders of a stage blend (orthographic views, gait strips)

Usage:
    python3 tools/horse/gen_horse.py <stage> [options]

Options:
    --ref          import the reference horse next to ours (side-by-side views)
    --frames a,b   render only these animation frames (anim/render stages)

Requires the `bpy` module (Blender as a Python module).
"""

import math
import os
import sys

import bpy
import bmesh
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
REPO = os.path.dirname(os.path.dirname(HERE))
REF_GLB = "/tmp/opencode/ref/bay-horse.glb"

TAU = math.pi * 2.0


# ---------------------------------------------------------------------------
# scene helpers
# ---------------------------------------------------------------------------

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_loft_object(name, stations, segments=20, cap_start=True, cap_end=True):
    """Build a tube surface through a list of cross-section stations.

    Each station: {center, w (half width), up, low (profile height),
    round (super-ellipse exponent)}.  The profile is an egg shape: the top
    half uses `up`, the bottom half `low`, so torsos can be deep-bellied.
    """
    bm = bmesh.new()
    rings = []
    n = len(stations)
    for i, s in enumerate(stations):
        c = Vector(s["center"])
        if i == 0:
            tangent = (Vector(stations[1]["center"]) - c).normalized()
        elif i == n - 1:
            tangent = (c - Vector(stations[i - 1]["center"])).normalized()
        else:
            tangent = (
                Vector(stations[i + 1]["center"]) - Vector(stations[i - 1]["center"])
            ).normalized()
        ref = Vector((0, 0, 1))
        if abs(tangent.dot(ref)) > 0.95:
            ref = Vector((0, 1, 0))
        side = ref.cross(tangent).normalized()
        upv = tangent.cross(side).normalized()
        ring = []
        e = s.get("round", 1.0)
        for k in range(segments):
            a = TAU * k / segments
            ca, sa = math.cos(a), math.sin(a)
            px = math.copysign(abs(ca) ** e, ca)
            h = s["up"] if sa >= 0 else s["low"]
            py = math.copysign(abs(sa) ** e, sa) * h
            ring.append(bm.verts.new(c + side * (px * s["w"]) + upv * py))
        rings.append(ring)

    for r0, r1 in zip(rings, rings[1:]):
        for k in range(segments):
            k2 = (k + 1) % segments
            bm.faces.new((r0[k], r0[k2], r1[k2], r1[k]))

    def cap(ring, forward):
        c = sum((v.co for v in ring), Vector()) / len(ring)
        cv = bm.verts.new(c)
        for k in range(len(ring)):
            k2 = (k + 1) % len(ring)
            bm.faces.new((ring[k], ring[k2], cv) if forward else (ring[k2], ring[k], cv))

    if cap_start:
        cap(rings[0], False)
    if cap_end:
        cap(rings[-1], True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    return link(obj)


def select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


# ---------------------------------------------------------------------------
# anatomy — all dimensions in metres, ground at z=0, horse faces -Y
# (Blender convention; the glTF export turns that into +Z facing)
# ---------------------------------------------------------------------------

# Torso: chest front -> tail root.  z is the section centre height,
# `up`/`low` are the distances from that centre to the topline / belly line.
BODY_STATIONS = [
    # y,     z,     w,    up,    low
    (-0.70, 1.04, 0.110, 0.18, 0.22),   # brisket front, between the forelegs
    (-0.60, 1.12, 0.185, 0.26, 0.32),   # chest
    (-0.50, 1.28, 0.235, 0.28, 0.40),   # withers front
    (-0.30, 1.36, 0.220, 0.24, 0.43),   # withers (topline 1.60)
    (-0.03, 1.29, 0.200, 0.235, 0.44),  # back
    (0.24, 1.28, 0.185, 0.24, 0.40),    # loin
    (0.50, 1.30, 0.210, 0.23, 0.37),    # croup
    (0.74, 1.24, 0.190, 0.24, 0.30),    # point of buttock
    (0.94, 1.16, 0.095, 0.16, 0.15),    # tail root
]

NECK_STATIONS = [
    (-0.58, 1.22, 0.185, 0.21, 0.23),   # neck base at the withers
    (-0.72, 1.42, 0.165, 0.19, 0.20),
    (-0.88, 1.60, 0.135, 0.15, 0.16),
    (-1.02, 1.74, 0.110, 0.135, 0.135), # upper neck
    (-1.12, 1.83, 0.095, 0.105, 0.105), # poll
]

HEAD_STATIONS = [
    (-1.10, 1.83, 0.095, 0.105, 0.105), # poll / skull
    (-1.18, 1.77, 0.110, 0.12, 0.145),  # between the eyes
    (-1.28, 1.68, 0.108, 0.115, 0.185), # cheeks / jaw
    (-1.40, 1.57, 0.078, 0.078, 0.10),  # start of the muzzle
    (-1.50, 1.48, 0.066, 0.06, 0.075),  # muzzle
    (-1.57, 1.43, 0.054, 0.054, 0.054), # lips / nose
]

# Legs hang almost straight; slight offsets give the natural stance.
FORE_LEG = {
    "x": 0.115,
    "stations": [   # y, z, w
        (-0.52, 1.00, 0.108),   # shoulder / elbow mass (blends into torso)
        (-0.53, 0.90, 0.095),   # upper arm
        (-0.54, 0.80, 0.075),   # elbow
        (-0.52, 0.47, 0.050),   # knee (carpus)
        (-0.51, 0.28, 0.036),   # cannon
        (-0.50, 0.16, 0.031),   # fetlock
    ],
}
HIND_LEG = {
    "x": 0.125,
    "stations": [
        (0.60, 1.08, 0.135),    # hip / thigh mass
        (0.50, 0.82, 0.100),    # stifle
        (0.56, 0.72, 0.090),    # upper gaskin
        (0.62, 0.62, 0.085),    # gaskin
        (0.70, 0.44, 0.055),    # hock
        (0.69, 0.28, 0.034),    # cannon
        (0.68, 0.16, 0.031),    # fetlock
    ],
}
HOOF = {"top": 0.155, "bottom": 0.0, "w": 0.055}

TAIL_STATIONS = [
    (0.94, 1.30, 0.060, 0.055, 0.055),
    (1.00, 1.14, 0.062, 0.055, 0.055),
    (1.04, 0.96, 0.058, 0.050, 0.050),
    (1.07, 0.76, 0.050, 0.045, 0.045),
    (1.09, 0.58, 0.038, 0.035, 0.035),
    (1.10, 0.45, 0.020, 0.020, 0.020),
]

# Mane: a mass falling along the crest onto the off side of the neck.
# y, z of the crest line, x offset toward the off side, then w/up/low.
MANE_STATIONS = [
    (-1.08, 1.89, 0.020, 0.030, 0.045, 0.030),
    (-0.98, 1.86, 0.030, 0.034, 0.055, 0.035),
    (-0.86, 1.77, 0.035, 0.036, 0.060, 0.040),
    (-0.72, 1.66, 0.040, 0.038, 0.065, 0.045),
    (-0.58, 1.56, 0.045, 0.036, 0.060, 0.045),
    (-0.46, 1.50, 0.050, 0.030, 0.050, 0.040),
]

EAR = {
    "base": (-1.08, 1.87),
    "len": 0.15,
}


def station_from(center, w, up, low, **kw):
    d = {"center": center, "w": w, "up": up, "low": low}
    d.update(kw)
    return d


def build_horse_mesh():
    parts = []

    parts.append(make_loft_object(
        "body",
        [station_from((0, y, z), w, up, low, round=0.92)
         for (y, z, w, up, low) in BODY_STATIONS],
        segments=24,
    ))
    parts.append(make_loft_object(
        "neck",
        [station_from((0, y, z), w, up, low, round=0.95)
         for (y, z, w, up, low) in NECK_STATIONS],
        segments=20,
    ))
    parts.append(make_loft_object(
        "head",
        [station_from((0, y, z), w, up, low, round=0.95)
         for (y, z, w, up, low) in HEAD_STATIONS],
        segments=16,
    ))

    for sign, leg in ((-1, FORE_LEG), (1, FORE_LEG)):
        st = [station_from((sign * leg["x"], y, z), w, w * 1.05, w * 1.05, round=1.0)
              for (y, z, w) in leg["stations"]]
        parts.append(make_loft_object(f"foreleg{sign}", st, segments=12))
        parts.append(make_loft_object(
            f"hoofF{sign}",
            [station_from((sign * leg["x"], leg["stations"][-1][0] - 0.005, z), w, w, w, round=0.9)
             for (z, w) in ((HOOF["top"], HOOF["w"] * 0.8), (0.06, HOOF["w"]), (0.0, HOOF["w"] * 0.95))],
            segments=12,
        ))
    for sign, leg in ((-1, HIND_LEG), (1, HIND_LEG)):
        st = [station_from((sign * leg["x"], y, z), w, w * 1.1, w * 1.1, round=1.0)
              for (y, z, w) in leg["stations"]]
        parts.append(make_loft_object(f"hindleg{sign}", st, segments=12))
        parts.append(make_loft_object(
            f"hoofH{sign}",
            [station_from((sign * leg["x"], leg["stations"][-1][0] - 0.005, z), w, w, w, round=0.9)
             for (z, w) in ((HOOF["top"], HOOF["w"] * 0.8), (0.06, HOOF["w"]), (0.0, HOOF["w"] * 0.95))],
            segments=12,
        ))

    parts.append(make_loft_object(
        "tail",
        [station_from((0, y, z), w, up, low, round=1.0)
         for (y, z, w, up, low) in TAIL_STATIONS],
        segments=10,
    ))

    parts.append(make_loft_object(
        "mane",
        [station_from((x, y, z), w, up, low, round=1.0)
         for (y, z, x, w, up, low) in MANE_STATIONS],
        segments=10,
    ))

    for sign in (-1, 1):
        bx, bz = EAR["base"]
        L = EAR["len"]
        parts.append(make_loft_object(
            f"ear{sign}",
            [station_from((sign * 0.055, bx, bz), 0.034, 0.02, 0.02),
             station_from((sign * 0.075, bx + 0.02, bz + L * 0.5), 0.026, 0.016, 0.016),
             station_from((sign * 0.085, bx + 0.05, bz + L), 0.007, 0.005, 0.005)],
            segments=8,
        ))

    # join everything into one object
    select_only(parts[0])
    for p in parts[1:]:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = parts[0]
    obj.name = "Horse"
    obj.data.name = "Horse"
    return obj


def finish_mesh(obj, voxel=0.009, smooth_iters=8, smooth_factor=0.5, decimate=0.65):
    select_only(obj)
    bpy.ops.object.modifier_add(type="REMESH")
    mod = obj.modifiers[-1]
    mod.mode = "VOXEL"
    mod.voxel_size = voxel
    bpy.ops.object.modifier_apply(modifier=mod.name)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for _ in range(smooth_iters):
        bmesh.ops.smooth_vert(bm, verts=list(bm.verts), factor=smooth_factor)
    bm.to_mesh(obj.data)
    bm.free()

    if decimate < 1.0:
        bpy.ops.object.modifier_add(type="DECIMATE")
        mod = obj.modifiers[-1]
        mod.ratio = decimate
        bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.ops.object.shade_smooth()
    return obj


# ---------------------------------------------------------------------------
# look-dev rendering
# ---------------------------------------------------------------------------

def lookdev_setup():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 800
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.62, 0.72, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    scene.world = world

    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 3.0
    sun_data.angle = math.radians(4)
    sun = link(bpy.data.objects.new("Sun", sun_data))
    sun.rotation_euler = (math.radians(55), 0, math.radians(140))

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 50
    cam = link(bpy.data.objects.new("Cam", cam_data))
    scene.camera = cam
    return cam


def aim(cam, pos, target):
    cam.location = pos
    d = (Vector(target) - Vector(pos)).normalized()
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def render_views(tag, frames=None, with_ref=False):
    cam = lookdev_setup()
    out = os.path.join(WORK, "render")
    os.makedirs(out, exist_ok=True)

    if with_ref and os.path.exists(REF_GLB):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=REF_GLB)
        ref_objs = [o for o in bpy.data.objects if o not in before]
    else:
        ref_objs = []

    views = {
        "side": ((6.0, 0.0, 0.95), (0, 0, 0.95)),
        "front": ((0.0, -6.0, 0.95), (0, 0, 0.95)),
        "three_quarter": ((3.6, -3.6, 1.7), (0, -0.1, 0.95)),
        "rear": ((2.8, 4.2, 1.6), (0, 0.2, 0.95)),
    }
    for name, (pos, target) in views.items():
        # keep both horses at the same camera depth: park the reference
        # beside ours (screen-left/right) for the side view, hide it otherwise
        ry = 2.2 if (ref_objs and name == "side") else -50.0
        for o in ref_objs:
            if o.parent is None:
                o.location.y = ry
        aim(cam, pos, target)
        bpy.context.scene.render.filepath = os.path.join(out, f"{tag}-{name}.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", f"{tag}-{name}.png")


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------

def stage_model(args):
    reset_scene()
    obj = build_horse_mesh()
    finish_mesh(obj)
    tri = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    print(f"model: {tri} triangles, {len(obj.data.vertices)} verts")

    select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")

    path = os.path.join(WORK, "horse_mesh.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    render_views("model", with_ref="--ref" in args)


# ---------------------------------------------------------------------------
# materials & texture baking
# ---------------------------------------------------------------------------

COAT_LIGHT = (0.200, 0.065, 0.020)
COAT_DARK = (0.105, 0.032, 0.010)
POINT_BLACK = (0.020, 0.014, 0.011)
HAIR_BLACK = (0.016, 0.012, 0.010)
HOOF_GREY = (0.075, 0.062, 0.052)


def _node(nt, kind, loc, **props):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        setattr(n, k, v)
    return n


def _math(nt, op, loc, a=None, b=None):
    n = _node(nt, "ShaderNodeMath", loc, operation=op)
    if a is not None:
        n.inputs[0].default_value = a
    if b is not None:
        n.inputs[1].default_value = b
    return n


def _ramp(nt, loc, stops):
    n = _node(nt, "ShaderNodeValToRGB", loc)
    el = n.color_ramp.elements
    while len(el) > 1:
        el.remove(el[-1])
    el[0].position, el[0].color = stops[0]
    for pos, col in stops[1:]:
        e = el.new(pos)
        e.color = col
    return n


MANE_LINE = [(-1.08, 1.89), (-0.98, 1.86), (-0.86, 1.77), (-0.72, 1.66), (-0.58, 1.56), (-0.46, 1.50)]
FORELOCK_C = (-1.05, 1.90)


def _smoothstep(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _dist_to_polyline(y, z, pts):
    best = 1e9
    for (y0, z0), (y1, z1) in zip(pts, pts[1:]):
        py, pz = y1 - y0, z1 - z0
        t = max(0.0, min(1.0, ((y - y0) * py + (z - z0) * pz) / (py * py + pz * pz)))
        dy, dz = y - (y0 + t * py), z - (z0 + t * pz)
        best = min(best, math.hypot(dy, dz))
    return best


def hair_mask_at(x, y, z):
    """0..1 mane / forelock / tail mask with smooth falloff."""
    m = _smoothstep(0.105, 0.075, _dist_to_polyline(y, z, MANE_LINE))
    m *= _smoothstep(-0.02, 0.02, x) * _smoothstep(1.30, 1.40, z)
    fd = math.hypot(y - FORELOCK_C[0], z - FORELOCK_C[1])
    m = max(m, _smoothstep(0.075, 0.045, fd))
    mt = _smoothstep(0.93, 0.97, y) * _smoothstep(1.34, 1.28, z)
    return max(m, mt)


def make_horse_material():
    """One material, all markings as smooth object-space masks (baked to texture)."""
    mat = bpy.data.materials.new("HorseCoat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = _node(nt, "ShaderNodeOutputMaterial", (1400, 0))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (1100, 0))
    nt.links.new(bsdf.outputs[0], out.inputs[0])

    texco = _node(nt, "ShaderNodeTexCoord", (-1400, 0))
    sep = _node(nt, "ShaderNodeSeparateXYZ", (-1200, 0))
    nt.links.new(texco.outputs["Object"], sep.inputs[0])
    Y, Z = sep.outputs["Y"], sep.outputs["Z"]

    # mottled bay base
    noise = _node(nt, "ShaderNodeTexNoise", (-1200, -300))
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(texco.outputs["Object"], noise.inputs[0])
    mottle = _ramp(nt, (-1000, -300), [(0.35, (0, 0, 0, 1)), (0.75, (1, 1, 1, 1))])
    nt.links.new(noise.outputs["Fac"], mottle.inputs[0])
    base = _node(nt, "ShaderNodeMix", (-750, -150), data_type="RGBA")
    base.inputs[6].default_value = (*COAT_DARK, 1)
    base.inputs[7].default_value = (*COAT_LIGHT, 1)
    nt.links.new(mottle.outputs[0], base.inputs[0])

    # black points below the knees / hocks
    pts = _ramp(nt, (-1000, 200), [(0.36, (1, 1, 1, 1)), (0.55, (0, 0, 0, 1))])
    nt.links.new(Z, pts.inputs[0])
    # darker muzzle: 0 at y=-1.38 rising to 1 at the nose
    y01 = _math(nt, "MULTIPLY_ADD", (-1000, 400))
    y01.inputs[1].default_value = -1.0 / 0.12
    y01.inputs[2].default_value = -1.38 / 0.12
    nt.links.new(Y, y01.inputs[0])
    muz = _ramp(nt, (-800, 400), [(0.0, (0, 0, 0, 1)), (1.0, (1, 1, 1, 1))])
    nt.links.new(y01.outputs[0], muz.inputs[0])
    m_pts_n = _math(nt, "MAXIMUM", (-600, 300))
    nt.links.new(pts.outputs[0], m_pts_n.inputs[0])
    nt.links.new(muz.outputs[0], m_pts_n.inputs[1])
    m_pts = m_pts_n.outputs[0]
    coat = _node(nt, "ShaderNodeMix", (-400, 0), data_type="RGBA")
    coat.inputs[7].default_value = (*POINT_BLACK, 1)
    nt.links.new(m_pts, coat.inputs[0])
    nt.links.new(base.outputs[2], coat.inputs[6])

    # hooves
    hoof_m = _ramp(nt, (-1000, 650), [(0.145, (1, 1, 1, 1)), (0.175, (0, 0, 0, 1))])
    nt.links.new(Z, hoof_m.inputs[0])
    z01 = _math(nt, "MULTIPLY", (-800, 800), b=1 / 0.165)
    nt.links.new(Z, z01.inputs[0])
    hoof_col = _node(nt, "ShaderNodeMix", (-600, 700), data_type="RGBA")
    hoof_col.inputs[6].default_value = (*HOOF_GREY, 1)
    hoof_col.inputs[7].default_value = (0.16, 0.13, 0.11, 1)
    nt.links.new(z01.outputs[0], hoof_col.inputs[0])

    # mane / forelock / tail mask: per-vertex attribute, smooth falloff
    attr = _node(nt, "ShaderNodeAttribute", (-600, 1200))
    attr.attribute_name = "hairmask"
    hair_m = attr.outputs["Fac"]

    # hair colour: dark streaks
    mapn = _node(nt, "ShaderNodeMapping", (-800, -1700))
    mapn.inputs["Scale"].default_value = (60.0, 6.0, 6.0)
    nt.links.new(texco.outputs["Object"], mapn.inputs[0])
    hnoise = _node(nt, "ShaderNodeTexNoise", (-600, -1700))
    hnoise.inputs["Scale"].default_value = 1.0
    hnoise.inputs["Detail"].default_value = 6.0
    nt.links.new(mapn.outputs[0], hnoise.inputs[0])
    hair_col = _node(nt, "ShaderNodeMix", (-400, -1700), data_type="RGBA")
    hair_col.inputs[6].default_value = (*HAIR_BLACK, 1)
    hair_col.inputs[7].default_value = (0.055, 0.040, 0.030, 1)
    nt.links.new(hnoise.outputs["Fac"], hair_col.inputs[0])

    body = _node(nt, "ShaderNodeMix", (0, -200), data_type="RGBA")
    nt.links.new(hair_m, body.inputs[0])
    nt.links.new(coat.outputs[2], body.inputs[6])
    nt.links.new(hair_col.outputs[2], body.inputs[7])
    with_hoof = _node(nt, "ShaderNodeMix", (200, -200), data_type="RGBA")
    nt.links.new(hoof_m.outputs[0], with_hoof.inputs[0])
    nt.links.new(body.outputs[2], with_hoof.inputs[6])
    nt.links.new(hoof_col.outputs[2], with_hoof.inputs[7])

    ao = _node(nt, "ShaderNodeAmbientOcclusion", (200, -600))
    ao.inputs["Distance"].default_value = 0.12
    aoc = _node(nt, "ShaderNodeMix", (500, -200), data_type="RGBA", blend_type="MULTIPLY")
    aoc.inputs[0].default_value = 1.0
    nt.links.new(with_hoof.outputs[2], aoc.inputs[6])
    nt.links.new(ao.outputs["Color"], aoc.inputs[7])
    nt.links.new(aoc.outputs[2], bsdf.inputs["Base Color"])

    # roughness: coat 0.42-0.58 mottled, hair 0.62, hoof 0.35
    r_coat = _ramp(nt, (500, -600), [(0.0, (0.50, 0.50, 0.50, 1)), (1.0, (0.66, 0.66, 0.66, 1))])
    nt.links.new(noise.outputs["Fac"], r_coat.inputs[0])
    r1 = _node(nt, "ShaderNodeMix", (700, -500), data_type="FLOAT")
    nt.links.new(hair_m, r1.inputs[0])
    nt.links.new(r_coat.outputs[0], r1.inputs[2])
    r1.inputs[3].default_value = 0.62
    r2 = _node(nt, "ShaderNodeMix", (900, -500), data_type="FLOAT")
    nt.links.new(hoof_m.outputs[0], r2.inputs[0])
    nt.links.new(r1.outputs[0], r2.inputs[2])
    r2.inputs[3].default_value = 0.35
    nt.links.new(r2.outputs[0], bsdf.inputs["Roughness"])
    return mat


def assign_materials(obj):
    me = obj.data
    attr = me.color_attributes.new("hairmask", 'FLOAT', 'POINT')
    for i, v in enumerate(me.vertices):
        attr.data[i].value = hair_mask_at(v.co.x, v.co.y, v.co.z)
    obj.data.materials.clear()
    obj.data.materials.append(make_horse_material())
    print("mats: single smooth-mask material + hairmask attribute")


def stage_mats(args):
    reset_scene()
    bpy.ops.wm.open_mainfile(filepath=os.path.join(WORK, "horse_mesh.blend"))
    obj = bpy.data.objects["Horse"]
    assign_materials(obj)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16

    size = 1024
    img_col = bpy.data.images.new("horse_basecolor", size, size)
    img_rough = bpy.data.images.new("horse_roughness", size, size, is_data=True)

    # add a bake target node to every material
    for mat in obj.data.materials:
        nt = mat.node_tree
        tex = _node(nt, "ShaderNodeTexImage", (300, 400))
        nt.nodes.active = tex
        tex.select = True

    def set_target(img):
        for mat in obj.data.materials:
            tex = mat.node_tree.nodes.active
            tex.image = img

    select_only(obj)
    set_target(img_col)
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=4)
    img_col.filepath_raw = os.path.join(WORK, "horse_basecolor.png")
    img_col.file_format = "PNG"
    img_col.save()
    print("baked basecolor")

    set_target(img_rough)
    bpy.ops.object.bake(type="ROUGHNESS", margin=4)
    img_rough.filepath_raw = os.path.join(WORK, "horse_roughness.png")
    img_rough.file_format = "PNG"
    img_rough.save()
    print("baked roughness")

    # single textured material for glTF
    tex_mat = bpy.data.materials.new("HorseCoat")
    tex_mat.use_nodes = True
    nt = tex_mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = _node(nt, "ShaderNodeTexImage", (-400, 200))
    tc.image = img_col
    nt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])
    tr = _node(nt, "ShaderNodeTexImage", (-400, -100))
    tr.image = img_rough
    tr.image.colorspace_settings.name = "Non-Color"
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
    obj.data.materials.clear()
    obj.data.materials.append(tex_mat)

    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "horse_textured.blend"))
    render_views("tex")


# ---------------------------------------------------------------------------
# rigging
# ---------------------------------------------------------------------------

BONES = [
    # name, head, tail, parent, connect
    ("root", (0, 0, 0), (0, 0.25, 0), None, False),
    ("spine.1", (0, 0.45, 1.22), (0, 0.05, 1.26), "root", False),
    ("spine.2", (0, 0.05, 1.26), (0, -0.35, 1.30), "spine.1", True),
    ("spine.3", (0, -0.35, 1.30), (0, -0.70, 1.18), "spine.2", True),
    ("neck.1", (0, -0.60, 1.30), (0, -0.90, 1.62), "spine.3", False),
    ("neck.2", (0, -0.90, 1.62), (0, -1.10, 1.80), "neck.1", True),
    ("head", (0, -1.10, 1.80), (0, -1.55, 1.45), "neck.2", True),
    ("tail.1", (0, 0.94, 1.28), (0, 1.05, 0.95), "spine.1", False),
    ("tail.2", (0, 1.05, 0.95), (0, 1.10, 0.50), "tail.1", True),
]
for _s, _tag in ((-1, "L"), (1, "R")):
    BONES += [
        (f"shoulder{_tag}", (_s * 0.13, -0.45, 1.25), (_s * 0.115, -0.54, 0.80), "spine.3", False),
        (f"fore{_tag}", (_s * 0.115, -0.54, 0.80), (_s * 0.115, -0.52, 0.47), f"shoulder{_tag}", True),
        (f"cannonF{_tag}", (_s * 0.115, -0.52, 0.47), (_s * 0.115, -0.50, 0.16), f"fore{_tag}", True),
        (f"footF{_tag}", (_s * 0.115, -0.50, 0.16), (_s * 0.115, -0.50, 0.0), f"cannonF{_tag}", True),
        (f"thigh{_tag}", (_s * 0.13, 0.62, 1.15), (_s * 0.125, 0.50, 0.82), "spine.1", False),
        (f"gaskin{_tag}", (_s * 0.125, 0.50, 0.82), (_s * 0.125, 0.70, 0.44), f"thigh{_tag}", True),
        (f"cannonH{_tag}", (_s * 0.125, 0.70, 0.44), (_s * 0.125, 0.68, 0.16), f"gaskin{_tag}", True),
        (f"footH{_tag}", (_s * 0.125, 0.68, 0.16), (_s * 0.125, 0.68, 0.0), f"cannonH{_tag}", True),
    ]


def build_armature():
    arm_data = bpy.data.armatures.new("HorseRig")
    arm = bpy.data.objects.new("HorseRig", arm_data)
    link(arm)
    select_only(arm)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    for name, head, tail, parent, connect in BONES:
        b = eb.new(name)
        b.head = head
        b.tail = tail
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def stage_rig(args):
    reset_scene()
    bpy.ops.wm.open_mainfile(filepath=os.path.join(WORK, "horse_textured.blend"))
    obj = bpy.data.objects["Horse"]
    arm = build_armature()
    select_only(obj)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    print("rig: bones", len(arm.data.bones), "verts", len(obj.data.vertices))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "horse_rigged.blend"))
    render_views("rig")


# ---------------------------------------------------------------------------
# animation: IK foot targets + FK body, baked to actions
# ---------------------------------------------------------------------------

FPS = 24
CLIPS = {  # name: frames
    "Idle": 96, "Walk": 34, "Trot": 22, "Gallop": 20, "Graze": 96, "Rear": 40,
}
# leg phase offsets per gait: (LH, LF, RH, RF)
GAIT_PHASE = {
    "Walk": {"LH": 0.00, "LF": 0.25, "RH": 0.50, "RF": 0.75},
    "Trot": {"LH": 0.50, "LF": 0.00, "RH": 0.00, "RF": 0.50},
    "Gallop": {"LH": 0.00, "LF": 0.50, "RH": 0.12, "RF": 0.62},
}
GAIT_STRIDE = {"Walk": (0.34, 0.10), "Trot": (0.44, 0.16), "Gallop": (0.66, 0.26)}
REST_FOOT = {"F": {"L": (-0.115, -0.50, 0.16), "R": (0.115, -0.50, 0.16)},
             "H": {"L": (-0.125, 0.68, 0.16), "R": (0.125, 0.68, 0.16)}}


def _deg(d):
    return math.radians(d)


def foot_path(gait, leg, p, lift_mul=1.0, stride_mul=1.0):
    """World position of a foot target for cycle phase p in [0,1)."""
    S, H = GAIT_STRIDE[gait]
    S *= stride_mul
    H *= lift_mul
    sw = 0.42
    rx, ry, rz = REST_FOOT["F" if leg[1] in "LF" else "H"][leg[0]]
    if p < sw:
        u = p / sw
        y = ry + S / 2 - S * u
        z = rz + H * math.sin(math.pi * u)
    else:
        v = (p - sw) / (1 - sw)
        y = ry - S / 2 + S * v
        z = rz
    return (rx, y, z)


def setup_ik(arm, tags=("L", "R")):
    """Foot + pole empties and IK constraints on both cannon bones."""
    targets = {}
    for tag in tags:
        for kind, bone in (("F", f"cannonF{tag}"), ("H", f"cannonH{tag}")):
            rest = REST_FOOT[kind][tag]
            tgt = bpy.data.objects.new(f"foot_{kind}{tag}", None)
            tgt.location = rest
            link(tgt)
            pb = arm.pose.bones[bone]
            con = pb.constraints.new("IK")
            con.target = tgt
            if kind == "F":
                # fore knees: pole keeps the carpus plane pointing forward
                pole = bpy.data.objects.new(f"pole_{kind}{tag}", None)
                pole.location = (rest[0], rest[1] - 0.7, 0.45)
                link(pole)
                con.pole_target = pole
                con.pole_angle = _deg(-90)
            else:
                # hind: no pole — bend stays in the leg's rest plane
                pole = None
            con.chain_count = 2
            targets[(kind, tag)] = (tgt, pole)
    return targets


def clear_ik(arm, targets):
    for (kind, tag), (tgt, pole) in targets.items():
        pb = arm.pose.bones[f"cannon{'F' if kind == 'F' else 'H'}{tag}"]
        for con in list(pb.constraints):
            pb.constraints.remove(con)
    for _, (tgt, pole) in targets.items():
        bpy.data.objects.remove(tgt)
        if pole is not None:
            bpy.data.objects.remove(pole)


def body_pose(clip, t):
    """Relative euler degrees for upper-body bones + root bob, cycle phase t."""
    d = {}
    bob = 0.0
    surge = 0.0
    if clip == "Idle":
        d["neck.1"] = (2.0 * math.sin(2 * math.pi * t / 2.5), 0, 0)
        d["head"] = (2.0 * math.sin(2 * math.pi * t / 3.1 + 1), 0, 3.0 * math.sin(2 * math.pi * t / 4.3))
        d["tail.1"] = (0, 0, 6.0 * math.sin(2 * math.pi * t / 2.9))
        d["tail.2"] = (0, 0, 8.0 * math.sin(2 * math.pi * t / 2.9 - 0.6))
        bob = 0.003 * math.sin(2 * math.pi * t / 2.5)
    elif clip == "Walk":
        d["neck.1"] = (2.0 * math.sin(2 * math.pi * 2 * t), 0, 0)
        d["head"] = (0, 0, 2.0 * math.sin(2 * math.pi * t))
        d["tail.1"] = (0, 0, 5.0 * math.sin(2 * math.pi * t * 1.5))
        d["tail.2"] = (0, 0, 7.0 * math.sin(2 * math.pi * t * 1.5 - 0.5))
        bob = 0.008 * math.sin(2 * math.pi * 2 * t + 0.3)
    elif clip == "Trot":
        d["spine.1"] = (2.0 * math.sin(2 * math.pi * 2 * t + 1.0), 0, 0)
        d["neck.1"] = (3.0 * math.sin(2 * math.pi * 2 * t + 2.0), 0, 0)
        d["head"] = (2.0 * math.sin(2 * math.pi * 2 * t + 2.6), 0, 0)
        d["tail.1"] = (0, 0, 6.0 * math.sin(2 * math.pi * t * 2))
        d["tail.2"] = (0, 0, 8.0 * math.sin(2 * math.pi * t * 2 - 0.5))
        bob = 0.014 * math.sin(2 * math.pi * 2 * t)
    elif clip == "Gallop":
        d["spine.1"] = (5.0 * math.sin(2 * math.pi * t + 1.2), 0, 0)
        d["spine.3"] = (4.0 * math.sin(2 * math.pi * t + 1.8), 0, 0)
        d["neck.1"] = (-8.0 + 6.0 * math.sin(2 * math.pi * t + 2.4), 0, 0)
        d["head"] = (-4.0 + 4.0 * math.sin(2 * math.pi * t + 3.0), 0, 0)
        d["tail.1"] = (-10.0 + 8.0 * math.sin(2 * math.pi * t), 0, 4.0 * math.sin(2 * math.pi * t + 1))
        d["tail.2"] = (6.0 * math.sin(2 * math.pi * t - 0.6), 0, 0)
        bob = 0.040 * math.sin(2 * math.pi * t + 0.8)
        surge = 0.05 * math.sin(2 * math.pi * t)
    elif clip == "Graze":
        d["neck.1"] = (40.0 + 1.5 * math.sin(2 * math.pi * t * 1.3), 0, 0)
        d["neck.2"] = (25.0 + 1.5 * math.sin(2 * math.pi * t * 1.3 + 0.4), 0, 0)
        d["head"] = (15.0 + 2.0 * math.sin(2 * math.pi * t * 2.6), 0, 0)
        d["tail.1"] = (0, 0, 6.0 * math.sin(2 * math.pi * t * 1.7))
        d["tail.2"] = (0, 0, 8.0 * math.sin(2 * math.pi * t * 1.7 - 0.6))
    elif clip == "Rear":
        pass
    return d, bob, surge


def rear_pose(t):
    """(root theta degrees, fore-lift 0..1, neck dict)."""
    if t < 0.35:
        u = t / 0.35
        theta = 50.0 * (u * u * (3 - 2 * u))
        lift = u * u * (3 - 2 * u)
    elif t < 0.70:
        theta = 50.0 + 1.5 * math.sin(t * 40)
        lift = 1.0
    else:
        u = (t - 0.70) / 0.30
        theta = 50.0 * (1 - (u * u * (3 - 2 * u)))
        lift = 1 - u * u * (3 - 2 * u)
    neck = {
        "neck.1": (-20.0 * theta / 50.0, 0, 0),
        "neck.2": (-10.0 * theta / 50.0, 0, 0),
        "head": (-5.0 * theta / 50.0, 0, 0),
        "tail.1": (35.0 * theta / 50.0, 0, 0),
        "tail.2": (15.0 * theta / 50.0, 0, 0),
    }
    return theta, lift, neck


def stage_anim(args):
    reset_scene()
    bpy.ops.wm.open_mainfile(filepath=os.path.join(WORK, "horse_rigged.blend"))
    arm = bpy.data.objects["HorseRig"]
    scene = bpy.context.scene
    scene.render.fps = FPS

    for clip, nframes in CLIPS.items():
        arm.animation_data_create()
        arm.animation_data.action = None
        # pose bones keep their last transform when the action is detached —
        # reset to rest so each clip bakes from a clean slate
        for pb in arm.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.scale = (1, 1, 1)
        use_ik = clip in ("Walk", "Trot", "Gallop", "Rear")
        targets = setup_ik(arm) if use_ik else {}
        scene.frame_start = 1
        scene.frame_end = nframes
        for f in range(1, nframes + 2):
            t = (f - 1) / nframes
            # feet
            if clip == "Rear":
                theta, lift, neckd = rear_pose(t)
                for kind in ("F", "H"):
                    for tag in ("L", "R"):
                        rx, ry, rz = REST_FOOT[kind][tag]
                        if kind == "F":
                            pos = (rx * (1 + 0.5 * lift), ry - 0.45 * lift, rz + 0.72 * lift)
                        else:
                            pos = (rx, ry, rz)
                        targets[(kind, tag)][0].location = pos
                        targets[(kind, tag)][0].keyframe_insert("location", frame=f)
                pb = arm.pose.bones["root"]
                R = math.radians(-theta)
                P = Vector((0, 0.68, 0.05))
                rot = Matrix.Rotation(R, 4, "X")
                D = Matrix.Translation(P) @ rot @ Matrix.Translation(-P)
                pb.location = D.translation
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = rot.to_euler()
                pb.keyframe_insert("location", frame=f)
                pb.keyframe_insert("rotation_euler", frame=f)
                pose_d = neckd
            else:
                pose_d, bob, surge = body_pose(clip, t)
                if use_ik:
                    for kind in ("F", "H"):
                        for tag in ("L", "R"):
                            leg = tag + kind  # e.g. "LF", "HR"
                            if clip in GAIT_STRIDE:
                                ph = GAIT_PHASE[clip][leg]
                                pos = foot_path(clip, leg, (t + ph) % 1.0)
                            else:
                                pos = REST_FOOT[kind][tag]
                            targets[(kind, tag)][0].location = pos
                            targets[(kind, tag)][0].keyframe_insert("location", frame=f)
                pb = arm.pose.bones["root"]
                pb.location = (0, surge, bob)
                pb.keyframe_insert("location", frame=f)
            # upper body
            for bname, (x, y, z) in pose_d.items():
                pb = arm.pose.bones[bname]
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = (_deg(x), _deg(y), _deg(z))
                pb.keyframe_insert("rotation_euler", frame=f)

        # bake constraint motion into plain keys
        select_only(arm)
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.select_all(action="SELECT")
        bpy.ops.nla.bake(frame_start=1, frame_end=nframes, step=1,
                         visual_keying=True, clear_constraints=True,
                         only_selected=False, bake_types={"POSE"})
        bpy.ops.object.mode_set(mode="OBJECT")
        arm.animation_data.action.name = clip
        arm.animation_data.action.use_fake_user = True
        clear_ik(arm, targets)
        print("anim:", clip, "baked", nframes, "frames")

    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "horse_anim.blend"))

    # gait strips for review
    cam = lookdev_setup()
    out = os.path.join(WORK, "render")
    os.makedirs(out, exist_ok=True)
    for clip in ("Walk", "Trot", "Gallop", "Graze", "Rear"):
        arm.animation_data.action = bpy.data.actions[clip]
        n = CLIPS[clip]
        for i, fr in enumerate((1, n // 4 + 1, n // 2 + 1, 3 * n // 4 + 1)):
            scene.frame_set(fr)
            aim(cam, (5.0, 0.0, 0.95), (0, 0, 0.95))
            scene.render.filepath = os.path.join(out, f"gait-{clip}-{i}.png")
            bpy.ops.render.render(write_still=True)
            print("rendered", f"gait-{clip}-{i}.png")


def stage_export(args):
    reset_scene()
    bpy.ops.wm.open_mainfile(filepath=os.path.join(WORK, "horse_anim.blend"))
    arm = bpy.data.objects["HorseRig"]
    ad = arm.animation_data
    for clip in CLIPS:
        tr = ad.nla_tracks.new()
        tr.name = clip
        tr.strips.new(clip, 1, bpy.data.actions[clip])
    out = os.path.join(REPO, "models", "horse-bay.glb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=out,
        export_format="GLB",
        export_animations=True,
        export_nla_strips=True,
        export_force_sampling=True,
        export_skins=True,
        export_def_bones=False,
        export_yup=True,
        export_apply=False,
    )
    print("exported", out, os.path.getsize(out), "bytes")


def main():
    args = sys.argv[1:]
    stage = args[0] if args else "model"
    os.makedirs(WORK, exist_ok=True)
    if stage == "model":
        stage_model(args)
    elif stage == "mats":
        stage_mats(args)
    elif stage == "rig":
        stage_rig(args)
    elif stage == "anim":
        stage_anim(args)
    elif stage == "export":
        stage_export(args)
    else:
        raise SystemExit(f"unknown stage: {stage}")


if __name__ == "__main__":
    main()