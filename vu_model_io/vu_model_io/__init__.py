bl_info = {
    "name": "Vector Unit Model, Collision & Animation (Beach Buggy Racing: Android, PC, PS4)",
    "author": "reverse engineered from Bunny.pmr + vu.zip",
    "version": (1, 4, 0),
    "blender": (3, 6, 0),
    "location": "File > Import / Export > Vector Unit Model",
    "description": "Import and export Vector Unit static and skinned model assets",
    "category": "Import-Export",
}

import json
import os
import re
from collections import defaultdict

import bpy
from bpy.props import BoolProperty, StringProperty, EnumProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from mathutils import Matrix, Vector

# Blender keeps submodules cached when an add-on is re-installed or re-enabled, which leaves old code running
# next to new code. Reload them (in dependency order) whenever they are already loaded.
import importlib
import sys
for _n in ("vu_format", "vu_build", "vu_collision", "vu_anim"):
    _m = sys.modules.get(__name__ + "." + _n)
    if _m is not None:
        importlib.reload(_m)

from . import vu_format as F
from . import vu_build as B
from . import vu_collision as C
from . import vu_anim as AN

import numpy as np

_REQUIRED = {B: ("packed_tangent_ok", "tri_tangent", "orthonormal_tangent", "normalize_weights", "convert_layout"),
             F: ("validate_model", "detect_layout", "tangent_code", "decode_vec"), C: ("build_collision", "validate_collision"),
             AN: ("anim_to_basis", "basis_to_anim", "read_animation")}


def _check_fresh():
    for mod, names in _REQUIRED.items():
        for n in names:
            if not hasattr(mod, n):
                raise RuntimeError("Vector Unit add-on files are out of date in memory (%s is missing). "
                                   "Close and reopen Blender once to finish updating the add-on." % n)


RZ180 = Matrix(((-1.0, 0.0, 0.0, 0.0), (0.0, -1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))


def _fp(p, on):
    """file space <-> Blender space: an exact 180 degree turn about Z (pure sign flips, its own inverse).
    The game faces +Y; Blender's front view (numpad 1) expects a model facing -Y."""
    return (-p[0], -p[1], p[2]) if on else (p[0], p[1], p[2])


def _flag(root, key, default):
    """Importer settings are remembered on the root so export always uses the same convention."""
    if root is not None and key in root:
        return bool(root[key])
    return bool(default)


IDENT = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


# =============================================================== IMPORT
def _short_name(mesh_name):
    parts = [p for p in mesh_name.split('|') if p]
    if len(parts) >= 2:
        return parts[-2]          # transform name, e.g. "|models|A|AShape" -> "A"
    return parts[0] if parts else 'Mesh'


def _get_material(name):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    return mat


def _build_armature(context, model, root, stem, ff=True):
    bones = model.bones
    arm_data = bpy.data.armatures.new(stem + "_Armature")
    arm_obj = bpy.data.objects.new(stem + "_Armature", arm_data)
    context.collection.objects.link(arm_obj)
    arm_obj.parent = root
    arm_data.display_type = 'OCTAHEDRAL'
    arm_obj.show_in_front = True

    view_layer = context.view_layer
    for o in view_layer.objects:
        o.select_set(False)
    view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')

    children = defaultdict(list)
    for i, b in enumerate(bones):
        if b.parent >= 0:
            children[b.parent].append(i)
    ebs = []
    for i, b in enumerate(bones):
        eb = arm_data.edit_bones.new(b.name)
        eb.head = Vector(_fp(b.pos, ff))
        ebs.append(eb)
    for i, b in enumerate(bones):
        head = Vector(_fp(b.pos, ff))
        tail = None
        for c in children.get(i, []):                     # point toward first distinct child
            d = Vector(_fp(bones[c].pos, ff)) - head
            if d.length > 1e-4:
                tail = head + d
                break
        if tail is None:
            if b.parent >= 0:
                d = head - Vector(_fp(bones[b.parent].pos, ff))
                tail = head + (d.normalized() * 0.05 if d.length > 1e-6 else Vector((0, 0, 0.05)))
            else:
                tail = head + Vector((0, 0, 0.05))
        ebs[i].tail = tail
        if b.parent >= 0:
            ebs[i].parent = ebs[b.parent]
    bpy.ops.object.mode_set(mode='OBJECT')

    for i, b in enumerate(bones):                          # keep the engine's raw data for exact export
        bone = arm_data.bones[b.name]
        bone['vu_idx'] = i
        bone['vu_quat'] = list(b.quat)                     # raw int16 W,X,Y,Z
        bone['vu_scale'] = list(b.scale)
    return arm_obj


def _build_mesh(context, model, mi, root, arm_obj, node_name, opts):
    e = B.extract_mesh(model, mi)
    verts, faces = e['verts'], e['faces']
    name = node_name or _short_name(e['name'])
    mesh = bpy.data.meshes.new(name)
    ff = opts.get('face_front', True)
    mesh.from_pydata([_fp(v['pos'], ff) for v in verts], [], faces)

    # material slots (one per distinct material, chunk -> slot)
    slot_of = {}
    for (grp, matname, lay) in e['chunk_info']:
        if matname not in slot_of:
            slot_of[matname] = len(slot_of)
            mesh.materials.append(_get_material(matname))
    chunk_slot = [slot_of[mn] for (_, mn, _) in e['chunk_info']]
    if faces:
        mesh.polygons.foreach_set('material_index', [chunk_slot[c] for c in e['face_chunk']])
        a = mesh.attributes.new('vu_chunk', 'INT', 'FACE')
        a.data.foreach_set('value', e['face_chunk'])

    # UVs (shared per vertex)
    if any('uv' in v for v in verts):
        uvl = mesh.uv_layers.new(name='UVMap')
        vidx = [0] * len(mesh.loops)
        mesh.loops.foreach_get('vertex_index', vidx)
        flat = []
        for vi in vidx:
            u, v = verts[vi].get('uv', (0.0, 0.0))
            flat += (u, 1.0 - v) if opts.get('flip_v', True) else (u, v)
        uvl.data.foreach_set('uv', flat)

    # normals
    if verts and 'nor' in verts[0]:
        if hasattr(mesh, 'use_auto_smooth'):              # < 4.1
            mesh.use_auto_smooth = True
        try:
            mesh.normals_split_custom_set_from_vertices([_fp(v['nor'], ff) for v in verts])
        except Exception as ex:
            print("VU import: could not set custom normals:", ex)

    # vertex colours (raw bytes / 255, no sRGB conversion -> exact round trip)
    if any('col' in v for v in verts):
        ca = mesh.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
        flat = []
        for v in verts:
            flat += v.get('col', (1.0, 1.0, 1.0, 1.0))
        ca.data.foreach_set('color', flat)

    # original packed tangents (so an unedited model keeps them byte for byte)
    if any('tan' in v for v in verts):
        ta = mesh.attributes.new('vu_tan', 'INT', 'POINT')
        ta.data.foreach_set('value', [v.get('tan', 0) for v in verts])

    # PC-only opaque bytes (kept verbatim so they round-trip)
    if any('xtra' in v for v in verts):
        for k in (0, 1):
            xa = mesh.attributes.new('vu_xtra%d' % k, 'INT', 'POINT')
            xa.data.foreach_set('value', [v.get('xtra', (0, 0))[k] for v in verts])

    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    context.collection.objects.link(obj)
    obj.parent = root

    # skin weights
    if arm_obj is not None and any('wi' in v for v in verts):
        bone_names = [b.name for b in model.bones]
        vgs = {}
        for vi, v in enumerate(verts):
            if 'wi' not in v:
                continue
            for k in range(4):
                w = v['ww'][k]
                if w == 0:
                    continue
                bi = v['wi'][k]
                if bi >= len(bone_names):
                    continue
                nm = bone_names[bi]
                vg = vgs.get(nm) or vgs.setdefault(nm, obj.vertex_groups.new(name=nm))
                vg.add([vi], w / 255.0, 'ADD')
        mod = obj.modifiers.new('Armature', 'ARMATURE')
        mod.object = arm_obj

    obj['vu_mesh_name'] = e['name']
    obj['vu_mesh_index'] = mi
    obj['vu_chunks'] = json.dumps([[g, mn] for (g, mn, _) in e['chunk_info']])
    return obj


_COL_COLORS = {'Rock': (0.45, 0.45, 0.45), 'Snow': (0.9, 0.9, 1.0), 'Ice': (0.5, 0.8, 1.0), 'Sand': (0.85, 0.75, 0.45),
               'Dirt': (0.4, 0.28, 0.15), 'Mud': (0.3, 0.2, 0.1), 'Grass': (0.2, 0.6, 0.2), 'Wood': (0.55, 0.35, 0.15),
               'Metal': (0.6, 0.65, 0.7), 'Water': (0.1, 0.3, 0.9), 'Glass': (0.7, 0.9, 0.9), 'Concrete': (0.6, 0.6, 0.55),
               'Plastic': (0.9, 0.3, 0.3), 'Ramp': (0.9, 0.6, 0.1), 'None': (0.8, 0.0, 0.8)}


def _load_any(filepath, platform=None):
    """Detect and parse either a collision mesh or a render model (extension is irrelevant)."""
    with open(filepath, 'rb') as fh:
        data = fh.read()
    errs = []
    try:
        return 'collision', C.read_collision(data)
    except Exception as ex:
        errs.append("collision mesh: %s" % ex)
    try:
        return 'model', F.read_model(data, platform)
    except Exception as ex:
        errs.append("model: %s" % ex)
    try:
        return 'animation', AN.read_animation(data)
    except Exception as ex:
        errs.append("animation: %s" % ex)
    raise ValueError("not a Vector Unit model, collision mesh or animation (%s)" % "; ".join(errs))


def _import_collision(context, cm, stem, opts):
    ff = opts.get('face_front', True)
    verts, tris, assets, flags, slots, table = C.collision_to_triangles(cm)
    mesh = bpy.data.meshes.new(stem)
    mesh.from_pydata([_fp(v, ff) for v in verts], [], tris)
    slot_of = {}
    for a in assets:
        if a not in slot_of:
            slot_of[a] = len(slot_of)
            mat = _get_collision_material(a) if a in C.MATERIAL_ASSETS else _get_material(a)
            mesh.materials.append(mat)
    mesh.polygons.foreach_set('material_index', [slot_of[a] for a in assets])
    ea = mesh.attributes.new('vu_edge', 'INT', 'FACE')
    ea.data.foreach_set('value', flags)
    sa = mesh.attributes.new('vu_slot', 'INT', 'FACE')
    sa.data.foreach_set('value', slots)
    mesh.update()
    obj = bpy.data.objects.new(stem, mesh)
    root = bpy.data.objects.new(stem + "_root", None)
    root.empty_display_type = 'PLAIN_AXES'
    context.collection.objects.link(root)
    context.collection.objects.link(obj)
    obj.parent = root
    root['vu_kind'] = 'collision'
    root['vu_face_front'] = 1 if ff else 0
    root['vu_col_table'] = json.dumps(table)
    obj['vu_col_hash'] = C.geometry_hash(verts, tris)
    for o in context.view_layer.objects:
        o.select_set(False)
    root.select_set(True)
    context.view_layer.objects.active = root
    return root, [obj]


def _node_worlds(model):
    """World matrix (column-vector convention) of every static node. The file stores row-vector matrices."""
    worlds = {}
    for i, n in enumerate(model.nodes):
        L = np.array(n.matrix, dtype=np.float64).reshape(4, 4).T
        worlds[i] = L if n.parent < 0 else worlds[n.parent] @ L
    return worlds


def import_vu(context, filepath, opts):
    _check_fresh()
    plat = {'ANDROID': 'mobile', 'PC': 'pc', 'PS4': 'ps4'}.get((opts.get('vertex_format') or 'AUTO').upper())
    kind, model = _load_any(filepath, plat)
    stem = os.path.splitext(os.path.basename(filepath))[0]
    if kind == 'collision':
        return _import_collision(context, model, stem, opts)
    if kind == 'animation':
        return _import_animation(context, model, stem, opts)

    root = bpy.data.objects.new(stem, None)
    root.empty_display_type = 'PLAIN_AXES'
    context.collection.objects.link(root)
    root['vu_materials'] = json.dumps(model.materials)
    root['vu_layouts'] = json.dumps([g.layout for g in model.groups])
    root['vu_platform'] = B.platform_of([g.layout for g in model.groups])
    root['vu_animated'] = 1 if model.animated else 0
    root['vu_face_front'] = 1 if opts.get('face_front', True) else 0
    root['vu_flip_v'] = 1 if opts.get('flip_v', True) else 0
    if not model.animated:
        root['vu_nodes'] = json.dumps([[n.name, list(n.matrix), n.mesh, n.parent] for n in model.nodes])

    arm_obj = None
    if model.animated and opts['armature']:
        arm_obj = _build_armature(context, model, root, stem, opts.get('face_front', True))

    mesh_node = {n.mesh: n.name for n in model.nodes if n.mesh >= 0}
    node_world = _node_worlds(model) if not model.animated else {}
    made = []
    for mi in range(len(model.meshes)):
        obj = _build_mesh(context, model, mi, root, arm_obj, mesh_node.get(mi), opts)
        ni = next((i for i, n in enumerate(model.nodes) if n.mesh == mi), None)
        if ni is not None and not model.animated:
            obj['vu_node'] = ni                                    # remembered so export can rebuild the node matrix
            W = node_world[ni]
            if not np.allclose(W, np.eye(4)):
                conv = np.diag([-1.0, -1.0, 1.0, 1.0]) if opts.get('face_front', True) else np.eye(4)
                obj.matrix_world = Matrix((conv @ W @ conv).tolist())
        made.append(obj)

    for o in context.view_layer.objects:
        o.select_set(False)
    root.select_set(True)
    context.view_layer.objects.active = root
    return root, made


# =============================================================== EXPORT
# =============================================================== ANIMATION
def _find_armature(context):
    """Active armature, or the armature belonging to the active/selected object, or the only armature in the file."""
    cands = []
    ao = context.active_object
    if ao is not None:
        cands.append(ao)
        cands.extend(list(ao.children))
        if ao.parent is not None:
            cands.append(ao.parent)
            cands.extend(list(ao.parent.children))
        for m in getattr(ao, 'modifiers', []):
            if m.type == 'ARMATURE' and m.object is not None:
                cands.append(m.object)
    cands.extend(context.selected_objects)
    for o in cands:
        if o is not None and o.type == 'ARMATURE':
            return o
    arms = [o for o in context.view_layer.objects if o.type == 'ARMATURE']
    if len(arms) == 1:
        return arms[0]
    raise RuntimeError("Select the model's armature first (import the .vap model, then import the animation).")


def _anim_setup(arm_obj):
    """Engine bind bones, Blender rest matrices (root space) and the face-turn matrix for this armature."""
    root = arm_obj.parent if (arm_obj.parent is not None and 'vu_materials' in arm_obj.parent) else None
    ff = _flag(root, 'vu_face_front', True)
    conv = RZ180 if ff else Matrix.Identity(4)
    root_inv = root.matrix_world.inverted() if root is not None else Matrix.Identity(4)
    bones, _ = _export_bones(arm_obj, root_inv, conv)
    to_root = root_inv @ arm_obj.matrix_world
    rest = [np.array(to_root @ arm_obj.data.bones[b.name].matrix_local, dtype=np.float64) for b in bones]
    return bones, rest, np.array(conv, dtype=np.float64), root


def _basis_channels(basis_frames):
    """list[f][b] 4x4 -> loc (nb,nf,3), quat (nb,nf,4 w,x,y,z), scale (nb,nf,3) with quaternion continuity."""
    nf = len(basis_frames)
    nb = len(basis_frames[0]) if nf else 0
    loc = np.zeros((nb, nf, 3)); quat = np.zeros((nb, nf, 4)); sc = np.ones((nb, nf, 3))
    for b in range(nb):
        prev = None
        for f in range(nf):
            p, R, s = AN.decompose(np.asarray(basis_frames[f][b], dtype=np.float64))
            q = np.array(AN.mat3_to_quat(R))
            if prev is not None and float(np.dot(q, prev)) < 0:
                q = -q
            prev = q
            loc[b, f], quat[b, f], sc[b, f] = p, q, s
    return loc, quat, sc


def _apply_action(context, arm_obj, names, loc, quat, sc, action_name, start_frame):
    """Create an Action holding sampled pose-bone keys. Uses the fast curve API (new slotted actions on
    Blender 4.4+/5.x, legacy fcurves before that) and falls back to keyframe_insert."""
    nb, nf = loc.shape[0], loc.shape[1]
    frames = [start_frame + i for i in range(nf)]
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    arm_obj.animation_data_create()
    action = bpy.data.actions.new(action_name)
    channels = []                                    # (bone, data_path, index, values[nf])
    for b, name in enumerate(names):
        for k in range(3):
            channels.append((name, 'location', k, loc[b, :, k]))
        for k in range(4):
            channels.append((name, 'rotation_quaternion', k, quat[b, :, k]))
        for k in range(3):
            channels.append((name, 'scale', k, sc[b, :, k]))
    try:
        if hasattr(action, 'slots'):                 # Blender 4.4+ layered actions
            slot = action.slots.new(id_type='OBJECT', name=arm_obj.name)
            layer = action.layers.new(name="Layer")
            strip = layer.strips.new(type='KEYFRAME')
            bag = strip.channelbag(slot, ensure=True)
            new_curve = lambda dp, idx, grp: bag.fcurves.new(data_path=dp, index=idx)
            arm_obj.animation_data.action = action
            arm_obj.animation_data.action_slot = slot
        else:
            new_curve = lambda dp, idx, grp: action.fcurves.new(data_path=dp, index=idx, action_group=grp)
            arm_obj.animation_data.action = action
        for name, prop, idx, vals in channels:
            fc = new_curve('pose.bones["%s"].%s' % (name, prop), idx, name)
            fc.keyframe_points.add(nf)
            co = np.empty(nf * 2, dtype=np.float32)
            co[0::2] = frames
            co[1::2] = vals
            fc.keyframe_points.foreach_set('co', co.tolist())
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()
    except Exception as ex:                          # last resort: slow but version-independent
        print("VU animation: fast curve API failed (%s); using keyframe_insert" % ex)
        arm_obj.animation_data.action = action
        for i, f in enumerate(frames):
            for b, name in enumerate(names):
                pb = arm_obj.pose.bones[name]
                pb.location = tuple(loc[b, i]); pb.rotation_quaternion = tuple(quat[b, i]); pb.scale = tuple(sc[b, i])
                pb.keyframe_insert('location', frame=f, group=name)
                pb.keyframe_insert('rotation_quaternion', frame=f, group=name)
                pb.keyframe_insert('scale', frame=f, group=name)
    return action


def _import_animation(context, anim, stem, opts):
    arm_obj = _find_armature(context)
    bones, rest, conv, root = _anim_setup(arm_obj)
    if anim.nbones != len(bones):
        raise RuntimeError("This animation drives %d bones but the armature '%s' has %d - import the matching model first."
                           % (anim.nbones, arm_obj.name, len(bones)))
    basis = AN.anim_to_basis(anim, bones, rest, conv)
    loc, quat, sc = _basis_channels(basis)
    start = context.scene.frame_start if opts.get('anim_at_current') else 1
    action = _apply_action(context, arm_obj, [b.name for b in bones], loc, quat, sc, stem, start)
    action['vu_loop'] = int(anim.flag)
    action['vu_bbox'] = [float(x) for x in anim.bbox]
    action['vu_frames'] = int(anim.nframes)
    if opts.get('anim_set_range', True):
        context.scene.frame_start = start
        context.scene.frame_end = start + anim.nframes - 1
        context.scene.render.fps = 30
    return arm_obj, []


def export_animation(context, filepath, opts):
    arm_obj = _find_armature(context)
    ad = arm_obj.animation_data
    if ad is None or ad.action is None:
        raise RuntimeError("'%s' has no active action to export" % arm_obj.name)
    bones, rest, conv, root = _anim_setup(arm_obj)
    scene = context.scene
    start = int(opts.get('frame_start') or scene.frame_start)
    end = int(opts.get('frame_end') or scene.frame_end)
    if end < start:
        raise RuntimeError("frame range is empty")
    keep = scene.frame_current
    basis = []
    try:
        for f in range(start, end + 1):
            scene.frame_set(f)
            basis.append([np.array(arm_obj.pose.bones[b.name].matrix_basis, dtype=np.float64) for b in bones])
    finally:
        scene.frame_set(keep)
    flag = int(ad.action.get('vu_loop', opts.get('loop', 0)))
    anim = AN.basis_to_anim(basis, bones, rest, conv, flag)
    AN.validate_animation(anim)
    with open(filepath, 'wb') as fh:
        fh.write(AN.write_animation(anim))
    return anim


def _find_root(objs):
    for ob in objs:
        cur = ob
        while cur is not None:
            if 'vu_materials' in cur:
                return cur
            cur = cur.parent
    return None


def _descendants(root, kind):
    out = []
    stack = list(root.children)
    while stack:
        o = stack.pop()
        if o.type == kind:
            out.append(o)
        stack.extend(o.children)
    return out


def _export_bones(arm_obj, root_inv, conv):
    """-> list[F.Bone], dict name->final index"""
    data = arm_obj.data
    bl = list(data.bones)
    order = {b.name: i for i, b in enumerate(bl)}

    def key(b):
        return (b.get('vu_idx', 10 ** 6 + order[b.name]), order[b.name])
    # topological, parents first, original index as priority
    done, final = set(), []
    pending = sorted(bl, key=key)
    while pending:
        progressed = False
        for b in list(pending):
            if b.parent is None or b.parent.name in done:
                final.append(b); done.add(b.name); pending.remove(b); progressed = True
                break
        if not progressed:
            raise RuntimeError("bone hierarchy has a cycle")
    index = {b.name: i for i, b in enumerate(final)}
    m = conv @ root_inv @ arm_obj.matrix_world
    out = []
    for b in final:
        head = m @ b.head_local
        if 'vu_quat' in b:
            q = tuple(int(x) for x in b['vu_quat'])
        else:
            Rb = np.array((m @ b.matrix_local).to_3x3(), dtype=np.float64)       # engine bone frame from the Blender bone
            q = tuple(int(x) for x in AN.rot_to_raw(Rb))
        sc = tuple(b['vu_scale']) if 'vu_scale' in b else (1.0, 1.0, 1.0)
        out.append(F.Bone(b.name, index[b.parent.name] if b.parent else -1, tuple(head), q, sc))
    return out, index


def _mesh_input(context, obj, matrix, opts, bone_index, skinned, layouts, materials, flip_v):
    """Collect one Blender mesh object as chunk/triangle/corner dicts for B.assemble."""
    dg = context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        if hasattr(me, 'corner_normals'):
            lnor = [tuple(n.vector) for n in me.corner_normals]
        else:
            me.calc_normals_split()
            lnor = [tuple(l.normal) for l in me.loops]
        uvl = me.uv_layers.active
        uv = [tuple(d.uv) for d in uvl.data] if uvl else [(0.0, 0.0)] * len(me.loops)
        if flip_v:
            uv = [(u, 1.0 - v) for u, v in uv]
        ca = me.color_attributes.get('Col') or (me.color_attributes.active_color if len(me.color_attributes) else None)
        col_point = col_corner = None
        if ca is not None:
            vals = [tuple(d.color) for d in ca.data]
            if ca.domain == 'POINT':
                col_point = vals
            else:
                col_corner = vals
        xa0, xa1 = me.attributes.get('vu_xtra0'), me.attributes.get('vu_xtra1')
        xtra_point = ([(a.value, b.value) for a, b in zip(xa0.data, xa1.data)]
                      if (xa0 is not None and xa1 is not None and xa0.domain == 'POINT') else None)
        tana = me.attributes.get('vu_tan')
        tan_point = [d.value for d in tana.data] if (tana is not None and tana.domain == 'POINT') else None
        chunka = me.attributes.get('vu_chunk')
        pchunk = [d.value for d in chunka.data] if (chunka is not None and chunka.domain == 'FACE') else None

        m3 = matrix.to_3x3()
        vpos = [tuple(matrix @ v.co) for v in me.vertices]
        vgnames = [g.name for g in obj.vertex_groups]
        skin = []
        if skinned:
            for v in me.vertices:
                pairs = [(bone_index[vgnames[g.group]], g.weight) for g in v.groups
                         if g.group < len(vgnames) and vgnames[g.group] in bone_index]
                skin.append(B.normalize_weights(pairs))

        # corner nors in the new space
        def tn(n):
            v = (m3 @ Vector(n))
            return tuple(v.normalized()) if v.length > 1e-12 else (0.0, 0.0, 1.0)

        # chunk assignment
        stored = json.loads(obj['vu_chunks']) if 'vu_chunks' in obj else []
        chunks = {}                                     # chunk id -> dict
        for tri in me.loop_triangles:
            poly = tri.polygon_index
            cid = pchunk[poly] if pchunk is not None else me.polygons[poly].material_index
            ch = chunks.get(cid)
            if ch is None:
                mat = me.materials[me.polygons[poly].material_index] if len(me.materials) else None
                mname = mat.name if mat else 'Default'
                if mname not in materials:
                    materials.append(mname)
                grp = stored[cid][0] if cid < len(stored) else 0
                ch = chunks[cid] = {'group': grp, 'material': materials.index(mname), 'tris': [], 'raw': []}
            ch['raw'].append(tri)

        # tangents: keep stored ones only while they are valid unit vectors; generate every other one
        # (missing/zero tangents break normal mapping and made the file unreadable for older readers)
        need_tan = any(bool(F.tangent_code(layouts[c['group']])) if c['group'] < len(layouts) else opts['tangents']
                       for c in chunks.values())
        tan_ok = [B.packed_tangent_ok(x) for x in tan_point] if tan_point is not None else None
        gen_needed = need_tan and (tan_point is None or not all(tan_ok))
        tacc = {}
        if gen_needed:
            for tri in me.loop_triangles:
                l0, l1, l2 = tri.loops
                v0, v1, v2 = tri.vertices
                tt = B.tri_tangent(vpos[v0], vpos[v1], vpos[v2], uv[l0], uv[l1], uv[l2])
                if tt is None:
                    continue
                for li, vi in zip(tri.loops, tri.vertices):
                    key = (vi, round(uv[li][0], 5), round(uv[li][1], 5))     # per UV island: seam-safe
                    a = tacc.get(key)
                    tacc[key] = tt if a is None else (a[0] + tt[0], a[1] + tt[1], a[2] + tt[2])

        for cid in sorted(chunks):
            ch = chunks[cid]
            for tri in ch['raw']:
                corners = []
                for k in range(3):
                    li = tri.loops[k]; vi = tri.vertices[k]
                    c = {'pos': vpos[vi], 'nor': tn(lnor[li]), 'uv': uv[li]}
                    if col_point is not None:
                        c['col'] = col_point[vi]
                    elif col_corner is not None:
                        c['col'] = col_corner[li]
                    if xtra_point is not None:
                        c['xtra'] = xtra_point[vi]
                    if tan_ok is not None and tan_ok[vi]:
                        c['tan'] = tan_point[vi]
                    elif gen_needed:
                        c['tan'] = B.orthonormal_tangent(tacc.get((vi, round(uv[li][0], 5), round(uv[li][1], 5))), c['nor'])
                    if skinned:
                        c['wi'], c['ww'] = skin[vi]
                    corners.append(c)
                ch['tris'].append(tuple(corners))
            del ch['raw']
        return [chunks[c] for c in sorted(chunks)], (col_point is not None or col_corner is not None)
    finally:
        ev.to_mesh_clear()


_COL_TYPES = {t for t, _ in C.MATERIAL_ASSETS.values()}
_COL_ITEMS = [(k, k, "Stored as type '%s', flags %d" % v) for k, v in C.MATERIAL_ASSETS.items()]


def _get_collision_material(asset):
    """Blender material for a VU collision material (created once, reused)."""
    mat = _get_material(asset)
    try:
        mat.vu_is_collision = True
        mat.vu_col_type = asset
    except Exception:
        pass
    base = asset.split('@')[0].split('_')[0]
    if base in _COL_COLORS:
        try:
            mat.diffuse_color = _COL_COLORS[base] + (1.0,)
        except Exception:
            pass
    return mat


def _col_asset_for(mat):
    """Collision material name to write for a Blender material - only engine-known names are accepted,
    so an exported file can never reference a material the game doesn't have."""
    if mat is None:
        return 'None'
    if getattr(mat, 'vu_is_collision', False):
        return mat.vu_col_type
    nm = _clean_material_name(mat.name)
    if nm in C.MATERIAL_ASSETS:
        return nm
    if '@' in nm and C.type_and_flags(nm)[0] in _COL_TYPES:
        return nm
    raise ValueError("Material '%s' is not a Vector Unit collision material. Tick it under Material Properties > "
                     "Vector Unit Collision Material, or use the VU tab in the 3D view sidebar (N) to add one." % mat.name)


def _clean_material_name(name):
    return re.sub(r'\.\d{3}$', '', name)                  # Blender "Rock.001" -> "Rock"


def _export_collision(context, filepath, opts, sel, root):
    ff = _flag(root, 'vu_face_front', opts.get('face_front', True))
    if root is not None:
        objs = _descendants(root, 'MESH')
        root_inv = root.matrix_world.inverted()
        table = json.loads(root['vu_col_table']) if 'vu_col_table' in root else []
    else:
        objs = [o for o in sel if o.type == 'MESH']
        root_inv = Matrix.Identity(4)
        table = []
    objs.sort(key=lambda o: o.name)
    if not objs:
        raise RuntimeError("Select a collision root (or mesh objects) to export")
    dg = context.evaluated_depsgraph_get()
    verts, tris, assets, flags, slots = [], [], [], [], []
    for obj in objs:
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            me.calc_loop_triangles()
            base = root_inv @ obj.matrix_world
            try:
                ident = (base == Matrix.Identity(4))
            except Exception:
                ident = False
            if ident:                                          # exact: pure sign flips, no float maths
                pos = [_fp(v.co, ff) for v in me.vertices]
            else:
                full = (RZ180 if ff else Matrix.Identity(4)) @ base
                pos = [tuple(full @ v.co) for v in me.vertices]
            ltri = [(tuple(t.vertices), t.polygon_index) for t in me.loop_triangles]
            ea = me.attributes.get('vu_edge'); sa = me.attributes.get('vu_slot')
            pe = [d.value for d in ea.data] if (ea is not None and ea.domain == 'FACE') else None
            ps = [d.value for d in sa.data] if (sa is not None and sa.domain == 'FACE') else None
            # stored per-face data is only trusted while the geometry is unchanged since import
            fresh = (not opts.get('regen_flags')) and obj.get('vu_col_hash') == C.geometry_hash(
                pos, [tuple(p.vertices) for p in me.polygons] if all(len(p.vertices) == 3 for p in me.polygons) else [])
            used = sorted({v for tri, _ in ltri for v in tri})
            remap = {old: len(verts) + i for i, old in enumerate(used)}
            verts.extend(pos[o] for o in used)
            for tri, poly in ltri:
                tris.append(tuple(remap[v] for v in tri))
                mi = me.polygons[poly].material_index
                assets.append(_col_asset_for(me.materials[mi] if mi < len(me.materials) else None))
                flags.append(pe[poly] if (fresh and pe is not None) else None)
                slots.append(ps[poly] if (ps is not None) else None)
        finally:
            ev.to_mesh_clear()
    cm = C.build_collision(verts, tris, assets, flags, table, slots)
    C.validate_collision(cm)                               # never write a file the game could choke on
    with open(filepath, 'wb') as fh:
        fh.write(C.write_collision(cm))
    return cm


def _update_node_matrices(nodes, meshes_in, root_inv, conv):
    """Rebuild the matrix of every mesh node from its object's transform. Unchanged nodes keep their exact stored
    values (so an untouched round trip stays byte-exact)."""
    c = np.array(conv, dtype=np.float64)
    obj_of = {}
    for mi in meshes_in:
        o = mi['obj']
        if 'vu_node' in o:
            obj_of[int(o['vu_node'])] = o
    stored = {}
    new_world = {}
    for i, n in enumerate(nodes):
        L = np.array(n.matrix, dtype=np.float64).reshape(4, 4).T
        stored[i] = L if n.parent < 0 else stored[n.parent] @ L
        if i in obj_of:
            ow = np.array(root_inv @ obj_of[i].matrix_world, dtype=np.float64)
            new_world[i] = c @ ow @ c                      # Blender space -> file space (c is its own inverse)
        else:
            new_world[i] = new_world[n.parent] @ L if n.parent >= 0 else L
        if i in obj_of and not np.allclose(new_world[i], stored[i], atol=1e-5):
            parent_world = new_world[n.parent] if n.parent >= 0 else np.eye(4)
            local = np.linalg.inv(parent_world) @ new_world[i]
            n.matrix = tuple(float(x) for x in local.T.flatten())      # back to the file's row-vector layout
        # else: keep n.matrix exactly as stored


def export_vu(context, filepath, opts):
    _check_fresh()
    sel = list(context.selected_objects)
    if context.active_object and context.active_object not in sel:
        sel.append(context.active_object)
    root = _find_root(sel)
    want = opts.get('export_type', 'AUTO')
    croot = root
    if croot is None:
        for ob in sel:
            cur = ob
            while cur is not None and croot is None:
                if cur.get('vu_kind') == 'collision':
                    croot = cur
                cur = cur.parent
    is_col = want == 'COLLISION' or (want == 'AUTO' and (
        (croot is not None and croot.get('vu_kind') == 'collision') or
        (root is None and any('vu_col_hash' in o for o in sel if o.type == 'MESH'))))
    if is_col:
        return _export_collision(context, filepath, opts, sel, croot if croot is not None else None)
    ff = _flag(root, 'vu_face_front', opts.get('face_front', True))
    fv = _flag(root, 'vu_flip_v', opts.get('flip_v', True))
    conv = RZ180 if ff else Matrix.Identity(4)
    if root is not None:
        mesh_objs = _descendants(root, 'MESH')
        mesh_objs.sort(key=lambda o: (o.get('vu_mesh_index', 10 ** 6), o.name))
        arms = _descendants(root, 'ARMATURE')
        root_inv = root.matrix_world.inverted()
        materials = json.loads(root['vu_materials'])
        layouts = json.loads(root['vu_layouts']) if 'vu_layouts' in root else []
        stem = root.name
    else:
        mesh_objs = [o for o in sel if o.type == 'MESH']
        arms = [o for o in sel if o.type == 'ARMATURE']
        root_inv = Matrix.Identity(4)
        materials, layouts = [], []
        stem = os.path.splitext(os.path.basename(filepath))[0]
    if not mesh_objs:
        raise RuntimeError("Select a Vector Unit root empty (or mesh objects) to export")

    # armature
    arm_obj = None
    for o in mesh_objs:
        for mod in o.modifiers:
            if mod.type == 'ARMATURE' and mod.object:
                arm_obj = mod.object
    if arm_obj is None and arms:
        arm_obj = arms[0]
    bones, bone_index = None, {}
    prev_pose = None
    if arm_obj is not None:
        bones, bone_index = _export_bones(arm_obj, root_inv, conv)
        prev_pose = arm_obj.data.pose_position
        arm_obj.data.pose_position = 'REST'                # export the bind pose
        context.view_layer.update()
    skinned = bones is not None

    try:
        meshes_in = []
        any_color = False
        group_ids = {0}
        for obj in mesh_objs:
            if 'vu_node' in obj and root is not None and 'vu_nodes' in root:
                matrix = conv                       # vertices stay in node-local space; the object's transform becomes the node matrix
            else:
                matrix = conv @ root_inv @ obj.matrix_world
            chunks, has_col = _mesh_input(context, obj, matrix, opts, bone_index,
                                          skinned, layouts, materials, fv)
            any_color |= has_col
            for c in chunks:
                group_ids.add(c['group'])
            name = obj.get('vu_mesh_name') or "|%s|%sShape" % (obj.name, obj.name)
            meshes_in.append({'name': name, 'chunks': chunks, 'orig': obj.get('vu_mesh_index', -1), 'obj': obj})
    finally:
        if prev_pose is not None:
            arm_obj.data.pose_position = prev_pose
            context.view_layer.update()

    ngroups = max(group_ids) + 1
    # platform: KEEP = whatever the model was imported as (new groups follow the same platform), or force one
    want = (opts.get('platform') or 'KEEP').upper()
    kept = (root.get('vu_platform') if root is not None and root.get('vu_platform') in B.PLATFORMS else None) or \
        (B.platform_of(layouts) if layouts else 'mobile')
    target = {'PC': 'pc', 'PS4': 'ps4', 'MOBILE': 'mobile'}.get(want, kept)
    glayouts = list(layouts[:ngroups])
    while len(glayouts) < ngroups:
        glayouts.append(B.pick_layout(skinned, opts['tangents'], any_color and opts['colors'], target))
    for gi, lay in enumerate(glayouts):
        if skinned != ('W' in lay):                       # keep file kind consistent
            glayouts[gi] = B.pick_layout(skinned, bool(F.tangent_code(lay)), 'C' in lay, target)
        elif want in ('PC', 'PS4', 'MOBILE'):
            glayouts[gi] = B.convert_layout(lay, target)

    # nodes (static only)
    nodes = None
    if not skinned:
        newidx = {mi['orig']: i for i, mi in enumerate(meshes_in) if mi['orig'] >= 0}
        nodes = []
        if root is not None and 'vu_nodes' in root:
            for name, mat, mesh, parent in json.loads(root['vu_nodes']):
                nodes.append(F.Node(name, mat, newidx.get(mesh, -1) if mesh >= 0 else -1, parent))
            _update_node_matrices(nodes, meshes_in, root_inv, conv)
        used = {n.mesh for n in nodes if n.mesh >= 0}
        if not nodes:
            nodes.append(F.Node(stem, IDENT, -1, -1))
        for i, mi in enumerate(meshes_in):
            if i not in used:
                nodes.append(F.Node(mi['obj'].name, IDENT, i, 0))

    model = B.assemble(materials,
                       [{'name': m['name'], 'chunks': m['chunks']} for m in meshes_in],
                       glayouts, bones=bones, nodes=nodes)
    F.validate_model(model)                               # never write a file the game could choke on
    data = F.write_model(model)
    with open(filepath, 'wb') as fh:
        fh.write(data)
    return model


# =============================================================== OPERATORS
class IMPORT_OT_vu_model(bpy.types.Operator, ImportHelper):
    """Import a Vector Unit model (VuStaticModelAsset / VuAnimatedModelAsset)"""
    bl_idname = "import_scene.vu_model"
    bl_label = "Import Vector Unit Model"
    bl_options = {'UNDO', 'PRESET'}
    filename_ext = ""
    filter_glob: StringProperty(default="*.*", options={'HIDDEN'})
    armature: BoolProperty(name="Import Skeleton", default=True,
                           description="Create an armature + vertex groups for skinned models")
    anim_set_range: BoolProperty(name="Set scene range / 30 fps (animations)", default=True)
    anim_at_current: BoolProperty(name="Start animation at the scene start frame", default=False)
    flip_v: BoolProperty(name="Flip V (game UVs start at the top)", default=True,
                         description="The engine's V=0 is the TOP of the texture; Blender's is the bottom. "
                                     "Keep on so UVs line up with the texture and export back correctly")
    vertex_format: EnumProperty(
        name="Vertex format", default='AUTO',
        items=[('AUTO', "Auto-detect", "Recognise the platform from the data"),
               ('ANDROID', "Android (BBR1)", "8-bit normals, float UVs"),
               ('PC', "PC", "Wide (16-bit / float) normals and tangents"),
               ('PS4', "PS4 (BBR1)", "Half-float UVs")],
        description="Force a platform if auto-detection picks the wrong vertex layout (rare, mostly tiny meshes)")
    face_front: BoolProperty(name="Face -Y (Blender front view)", default=True,
                             description="Turn the model 180 degrees about Z so it faces -Y like a normal Blender "
                                         "character. Reversed exactly on export - the file keeps the game's XYZ")

    def execute(self, context):
        try:
            root, made = import_vu(context, self.filepath, {'armature': self.armature, 'flip_v': self.flip_v, 'face_front': self.face_front,
                         'anim_set_range': self.anim_set_range, 'anim_at_current': self.anim_at_current,
                         'vertex_format': self.vertex_format})
        except Exception as ex:
            self.report({'ERROR'}, "VU import failed: %s" % ex)
            return {'CANCELLED'}
        if not made and root is not None and root.type == 'ARMATURE':
            self.report({'INFO'}, "Imported animation onto '%s'" % root.name)
            return {'FINISHED'}
        self.report({'INFO'}, "Imported %d mesh object(s) - coordinates kept exactly as XYZ (Z-up), no axis conversion" % len(made))
        return {'FINISHED'}


class EXPORT_OT_vu_model(bpy.types.Operator, ExportHelper):
    """Export the selected Vector Unit root (or meshes) as a Vector Unit model"""
    bl_idname = "export_scene.vu_model"
    bl_label = "Export Vector Unit Model"
    filename_ext = ".vap"
    filter_glob: StringProperty(default="*.*", options={'HIDDEN'})
    tangents: BoolProperty(name="Tangents (new vertex groups)", default=False,
                           description="Add tangents when a vertex group has no original layout")
    colors: BoolProperty(name="Vertex Colors (new vertex groups)", default=False,
                         description="Write the 'Col' attribute when a vertex group has no original layout")
    flip_v: BoolProperty(name="Flip V (game UVs start at the top)", default=True,
                         description="Only used when the model was not imported with this add-on "
                                     "(imported models remember their own setting)")
    face_front: BoolProperty(name="Face -Y (Blender front view)", default=True,
                             description="Only used when the model was not imported with this add-on")
    export_type: EnumProperty(
        name="Type", default='AUTO',
        items=[('AUTO', "Auto", "Use the type the file was imported as"),
               ('RENDER', "Render model", "VuStaticModelAsset / VuAnimatedModelAsset"),
               ('COLLISION', "Collision mesh", "VuCollisionMeshAsset (Bullet BVH is regenerated)")])
    platform: EnumProperty(
        name="Platform", default='KEEP',
        items=[('KEEP', "Same as imported", "Write the vertex format the model was imported with (new meshes: mobile)"),
               ('MOBILE', "Android (Beach Buggy Racing 1)", "36-byte skinned vertices: 8-bit normals/tangents, float UVs"),
               ('PC', "PC", "Wider vertices (44 bytes skinned): 16-bit normals/tangents. The exact PC encoding is detected "
                            "when a PC file is imported; forcing PC on another model assumes 16-bit snorm"),
               ('PS4', "PS4 (Beach Buggy Racing 1)", "32-byte skinned vertices: half-float UVs (layout from BunnyPS4.pmr)")])
    regen_flags: BoolProperty(name="Regenerate collision edge flags", default=False,
                              description="Always recompute the per-triangle edge flags (done automatically "
                                          "when the geometry was edited after import)")

    def execute(self, context):
        try:
            res = export_vu(context, self.filepath,
                            {'tangents': self.tangents, 'colors': self.colors, 'flip_v': self.flip_v, 'face_front': self.face_front,
                             'export_type': self.export_type, 'regen_flags': self.regen_flags,
                             'platform': self.platform})
        except Exception as ex:
            self.report({'ERROR'}, "VU export failed: %s" % ex)
            return {'CANCELLED'}
        if isinstance(res, C.CollisionMesh):
            self.report({'INFO'}, "Exported collision mesh: %d triangles, %d material(s)" % (res.ntri, len(res.mats)))
        else:
            self.report({'INFO'}, "Exported %d mesh(es), %d group(s)" % (len(res.meshes), len(res.groups)))
        return {'FINISHED'}


class VU_OT_add_collision_material(bpy.types.Operator):
    """Add the chosen Vector Unit collision material to the active mesh (and assign it to the selected faces in Edit Mode)"""
    bl_idname = "vu.add_collision_material"
    bl_label = "Add / Assign VU Collision Material"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            self.report({'ERROR'}, "Select a mesh object first")
            return {'CANCELLED'}
        mat = _get_collision_material(context.scene.vu_col_new_type)
        idx = -1
        for i, m in enumerate(obj.data.materials):
            if m == mat:
                idx = i
                break
        if idx < 0:
            obj.data.materials.append(mat)
            idx = len(obj.data.materials) - 1
        obj.active_material_index = idx
        if obj.mode == 'EDIT':
            bpy.ops.object.material_slot_assign()
        return {'FINISHED'}


class VU_OT_create_collision_materials(bpy.types.Operator):
    """Create every Vector Unit collision material in this file"""
    bl_idname = "vu.create_collision_materials"
    bl_label = "Create All VU Collision Materials"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        for name in C.MATERIAL_ASSETS:
            _get_collision_material(name)
        self.report({'INFO'}, "Created %d collision materials" % len(C.MATERIAL_ASSETS))
        return {'FINISHED'}


class MATERIAL_PT_vu_collision(bpy.types.Panel):
    bl_label = "Vector Unit Collision Material"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def draw(self, context):
        mat = context.material
        lay = self.layout
        lay.prop(mat, "vu_is_collision")
        col = lay.column()
        col.active = mat.vu_is_collision
        col.prop(mat, "vu_col_type")
        t, f = C.MATERIAL_ASSETS[mat.vu_col_type]
        col.label(text="Stored as: %s   flags %d" % (t, f))


class VIEW3D_PT_vu_collision(bpy.types.Panel):
    bl_label = "Vector Unit Collision"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "VU"

    def draw(self, context):
        lay = self.layout
        lay.prop(context.scene, "vu_col_new_type", text="Surface")
        lay.operator("vu.add_collision_material", icon='MATERIAL')
        lay.operator("vu.create_collision_materials")
        obj = context.active_object
        if obj is not None and obj.type == 'MESH':
            box = lay.box()
            box.label(text="Materials on '%s':" % obj.name)
            for i, m in enumerate(obj.data.materials):
                if m is None:
                    continue
                ok = getattr(m, 'vu_is_collision', False) or _clean_material_name(m.name) in C.MATERIAL_ASSETS
                box.label(text="%d  %s" % (i, m.name), icon='CHECKMARK' if ok else 'ERROR')


class EXPORT_OT_vu_animation(bpy.types.Operator, ExportHelper):
    """Export the armature's active action as a Vector Unit animation (sampled once per frame)"""
    bl_idname = "export_scene.vu_animation"
    bl_label = "Export Vector Unit Animation"
    filename_ext = ".vap"
    filter_glob: StringProperty(default="*.*", options={'HIDDEN'})
    use_scene_range: BoolProperty(name="Use scene frame range", default=True,
                                  description="Export scene start..end; off = the action's own frame range")
    loop: BoolProperty(name="Loop flag", default=False,
                       description="Only used when the action was not imported from a Vector Unit file")

    def execute(self, context):
        try:
            if self.use_scene_range:
                fs = fe = None
            else:
                ad = _find_armature(context).animation_data
                fs, fe = (int(x) for x in ad.action.frame_range)
            anim = export_animation(context, self.filepath, {'frame_start': fs, 'frame_end': fe, 'loop': int(self.loop)})
        except Exception as ex:
            self.report({'ERROR'}, "VU animation export failed: %s" % ex)
            return {'CANCELLED'}
        self.report({'INFO'}, "Exported %d frames x %d bones" % (anim.nframes, anim.nbones))
        return {'FINISHED'}


def _menu_import(self, context):
    self.layout.operator(IMPORT_OT_vu_model.bl_idname, text="Vector Unit Model")


def _menu_export(self, context):
    self.layout.operator(EXPORT_OT_vu_model.bl_idname, text="Vector Unit Model")
    self.layout.operator(EXPORT_OT_vu_animation.bl_idname, text="Vector Unit Animation")


classes = (IMPORT_OT_vu_model, EXPORT_OT_vu_model, EXPORT_OT_vu_animation, VU_OT_add_collision_material,
           VU_OT_create_collision_materials, MATERIAL_PT_vu_collision, VIEW3D_PT_vu_collision)


def register():
    bpy.types.Material.vu_is_collision = BoolProperty(
        name="Is VU collision material", default=False,
        description="Export this material as a Vector Unit collision surface")
    bpy.types.Material.vu_col_type = EnumProperty(name="Surface", items=_COL_ITEMS, default='Rock')
    bpy.types.Scene.vu_col_new_type = EnumProperty(name="Surface", items=_COL_ITEMS, default='Rock')
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(_menu_import)
    bpy.types.TOPBAR_MT_file_export.append(_menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu_import)
    bpy.types.TOPBAR_MT_file_export.remove(_menu_export)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    del bpy.types.Material.vu_is_collision
    del bpy.types.Material.vu_col_type
    del bpy.types.Scene.vu_col_new_type


if __name__ == "__main__":
    register()
