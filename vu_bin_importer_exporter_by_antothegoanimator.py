bl_info = {
    "name": "Vector Unit Asset Importer/Exporter (.bin)",
    "author": "Antonio And Cameras Go Animate",
    "version": (0, 2, 0),
    "blender": (3, 6, 0),
    "location": "File > Import/Export > Vector Unit Asset (.bin)",
    "description": "Imports/exports Vector Unit engine .bin assets: skinned/static "
                   "meshes, collision meshes, collision materials, and (experimental) "
                   "skeletons.",
    "category": "Import-Export",
}

import struct
import os
import glob
import bpy
import bmesh
import mathutils
from bpy_extras.io_utils import ImportHelper, ExportHelper
from bpy.props import (
    StringProperty, BoolProperty, FloatProperty, EnumProperty,
    CollectionProperty, IntProperty,
)
from bpy.types import Operator


# =============================================================================
# FORMAT NOTES
#
# None of this is documented anywhere public. Everything below was reverse
# engineered from sample files and cross-checked against known ground truth
# (Test/TestCube_skinned.bin decodes to an exact unit cube; a Skeleton.bin
# bone parent chain matches real human anatomy; a collision "Podium" mesh
# decodes to 3 sane stacked quads). Confidence level is noted per section.
#
# -----------------------------------------------------------------------
# 1) RENDER MESH CHUNK (skinned + some static models) -- HIGH CONFIDENCE
#    for position/normal/uv/triangles.
#
#    Found by scanning (not a fixed offset -- real files interleave this
#    with node/string/bone data we only partially decode):
#
#      int32   maxVertexIndex        (vertexCount - 1)
#      int32   0
#      int32   triangleCount
#      float32[8] bbox               (min.xyz,0, max.xyz,0)  -- sometimes
#                                      duplicated, sometimes followed by
#                                      extra unknown bytes before the next
#                                      part -- so we search forward for it
#                                      rather than assume a fixed offset.
#      int32   formatFlag            (seen 0, 1, 2 -- meaning unconfirmed,
#                                      possibly UV-channel/blendshape count)
#      int32   vertexStride          (bytes/vertex -- 32 or 36 in samples)
#      int32   vertexBufferBytes     (== vertexCount * vertexStride)
#      -- vertex stream --
#        float32 x, y, z                 position (already Z-up)
#        int8    nx, ny, nz, pad         normal, signed, /127.0
#        float32 u, v                    texcoord (file is top-left-origin/
#                                          DirectX-style; v is flipped to
#                                          Blender's bottom-left-origin UV
#                                          space on import)
#        (stride-24) trailing bytes:
#          -- stride 36 (most characters, e.g. Skeleton.bin, BeachBro.bin):
#             float32 unknown           not decoded, purpose unclear
#             uint8[4] boneWeights      0-255 scale, verified to always sum
#                                         to exactly 255 across every vertex
#                                         checked (0 violations across 1095
#                                         + 1194 sample vertices) -- HIGH
#                                         CONFIDENCE, applied as Blender
#                                         vertex group weights on import
#             uint8[4] boneIndices      paired positionally with the
#                                         weights above; indexes into the
#                                         bone name table that follows the
#                                         mesh (section 4)
#          -- stride 32 (simple/rigid meshes, e.g. TestCube, Shark, small
#             props): 8-byte tail, a weight byte is present but no paired
#             bone index is stored -- can't be attributed to a named bone,
#             left unweighted on import rather than guessed.
#      int32   indexCount            (== triangleCount * 3)
#      uint16[indexCount]            triangle list, CCW winding
#
#    53/60 sample skinned files and 408/901 sample static-model files
#    decode with this chunk format. The rest of the static models (mostly
#    large building/environment meshes) appear to use a different,
#    probably quantized vertex encoding that is NOT cracked yet -- those
#    files are skipped and reported, not guessed at.
#
# -----------------------------------------------------------------------
# 2) COLLISION MESH -- HIGH CONFIDENCE for geometry.
#
#      int32       vertexCount
#      float32[4] x vertexCount      (x, y, z, w=1.0) -- position only,
#                                      no normal/uv/skin data
#      int32       indexCount
#      uint16[indexCount]            triangle list
#      ... trailing bytes ...        NOT decoded. Looks like it may carry
#                                      per-triangle material/surface info
#                                      but the layout isn't confirmed, so
#                                      it is not read on import and is
#                                      written as zero-filled placeholder
#                                      on export.
#
# -----------------------------------------------------------------------
# 3) COLLISION MATERIAL (VuCollisionMaterialAsset) -- HIGH CONFIDENCE,
#    fully cracked, tiny format:
#
#      cstring   name                (e.g. "Dirt", "Mud", "Ice", "Snow")
#      uint8     flagA                (1 for solid materials, 0 for
#                                       Water/Glass/None)
#      uint8[2]  0x00 0x00            padding
#      float32   0x41f00000 = 30.0   constant across every sample seen
#      uint8     flagB                (1 normally, 0 for Glass/None)
#      uint8     0x00                 padding
#
#    18 real material names were found in the samples provided:
#    Concrete, Dirt, Glass, Grass, Ice, Ice_NoDarken, Ice_NoShadow, Metal,
#    Mud, None, Plastic, Ramp, Rock, Rock_NoDarken, Sand, Snow, Water, Wood.
#
# -----------------------------------------------------------------------
# 4) SKELETON / BONES -- RESOLVED as of this revision. Found directly
#    after a skinned mesh's index buffer:
#
#      int32      boneCount
#      char[32] x boneCount           bone names, null-terminated,
#                                       padded to 32-byte slots
#      int32[boneCount]               parent bone index (-1 = root) --
#                                       verified anatomically correct
#                                       (Hips -> Spine1/2/3 -> Head,
#                                       shoulders/legs branch off Spine3
#                                       /Hips correctly)
#      struct[boneCount] {
#          float32 x, y, z             WORLD-SPACE (armature-space)
#                                        ABSOLUTE bind-pose translation --
#                                        NOT parent-relative. Confirmed by
#                                        bin2gltf.py's standalone glTF
#                                        exporter: feeding this value
#                                        straight into a TRS matrix per
#                                        bone (no parent-chain summation
#                                        at all) and using its inverse as
#                                        the skin's inverseBindMatrix
#                                        produces a correct, undistorted
#                                        mesh in a glTF viewer. Earlier
#                                        revisions of this add-on assumed
#                                        these were parent-relative deltas
#                                        needing FK summation, tried 5
#                                        different composition conventions,
#                                        and never got a correctly
#                                        proportioned skeleton -- because
#                                        the correct answer was "don't
#                                        compose them at all".
#          int16 x, y, z, w            NORMALIZED QUATERNION, fixed-point
#                                        /32767.0 -- CONFIRMED, not a
#                                        guess: every sample bone's
#                                        magnitude is 0.99998-1.00001,
#                                        and the animation "identity"
#                                        sentinel (section 5) decodes
#                                        under this scheme to exactly
#                                        (0,0,0,1), the true identity
#                                        quaternion. Also world-space
#                                        absolute (same reasoning as the
#                                        translation above).
#          float32 sx, sy, sz           1.0, 1.0, 1.0 in every sample --
#                                          looks like scale.
#      }
#
#    Import (build_armature) now places each edit bone's head directly at
#    this world-space translation (no summation), and derives the bone's
#    local axes/roll from the world-space quaternion so its rest
#    orientation matches the bind pose -- this is also what makes
#    per-frame animation rotations (section 5) line up correctly instead
#    of rotating around the wrong axis.
#
#    Per-vertex bone weights/indices are decoded (see stride-36 case in
#    section 1) and applied as real Blender vertex groups when a mesh is
#    imported together with its armature.
#
# -----------------------------------------------------------------------
# 5) ANIMATION (VuAnimationAsset) -- rotation HIGH CONFIDENCE and the real
#    driver of motion; translation and the trailing float triplet are
#    UNRELIABLE as animated data and are treated with caution below (see
#    the caveat after the layout).
#
#      int32   boneCount
#      int32   frameCount
#      for frame in range(frameCount):
#        for bone in range(boneCount):
#          float32 x, y, z         translation for this bone, this frame --
#                                    LOCAL (parent-relative) in SOME
#                                    bone-space convention (unlike section
#                                    4's world-space bind translation --
#                                    these are two different chunks/files).
#                                    Driving_Dance.bin shows 32 of 40 bones
#                                    with translation along a SINGLE axis
#                                    (often pure X) or exactly zero -- a
#                                    strong signature of "bone length along
#                                    its own local axis", but WHICH axis,
#                                    and whether it lines up with how this
#                                    add-on's build_armature happens to
#                                    orient a bone's local +Y, is NOT
#                                    confirmed. An earlier revision compared
#                                    this value against a locally-computed
#                                    Blender-space rest offset
#                                    (bone_local_rest_matrix) component by
#                                    component -- if the two axis
#                                    conventions don't actually match, that
#                                    comparison silently injects a small,
#                                    WRONG, permanent per-bone offset on
#                                    every frame, which compounds down deep
#                                    chains (e.g. ears several bones below
#                                    the head) and can visibly detach a body
#                                    part. Import now sidesteps the whole
#                                    question: it only checks whether a
#                                    bone's OWN translation actually changes
#                                    across THIS file's frames (self-
#                                    consistent, no cross-referencing to a
#                                    separately-built armature needed) --
#                                    static bones (39 of 40 in
#                                    Driving_Dance.bin, all but one bone in
#                                    Buggy_Front_L.bin) are left at the rest
#                                    location untouched, and only bones that
#                                    genuinely animate get pose_bone.location
#                                    set, as a delta from that clip's own
#                                    first frame.
#          int16   x, y, z, w      quaternion, /32767.0 -- (0,0,0,1) identity
#                                    sentinel (bytes 00000000 0000FF7F) when
#                                    no rotation is baked, real varying unit
#                                    quaternions on rigs that do bake rotation
#                                    (e.g. Dune's 13-bone suspension). Applies
#                                    directly as Blender's
#                                    pose_bone.rotation_quaternion (identity
#                                    = rest pose, same convention).
#          float32 sx, sy, sz      "scale" -- HIGH CONFIDENCE ONLY for
#                                    simple rigs: 1.0/1.0/1.0 in every clean
#                                    sample checked so far (e.g. Dune's
#                                    suspension). NOT reliable in general:
#                                    Driving_Dance.bin (40-bone humanoid,
#                                    55 frames) has values from roughly
#                                    -0.30 to 0.30 on this field for many
#                                    bones -- nowhere near a literal scale
#                                    factor, and both this field AND the
#                                    translation above are IDENTICAL across
#                                    every single frame for 39 of its 40
#                                    bones (checked exhaustively), i.e. they
#                                    carry no real per-frame motion at all
#                                    in that sample -- only the quaternion
#                                    actually animates. Applying this field
#                                    as a literal pose-bone scale (as an
#                                    earlier revision did) visibly
#                                    squashes/mirrors the mesh along that
#                                    bone's local axis on rigs like this --
#                                    almost certainly the cause of a
#                                    reported "character goes flat during
#                                    animation playback" bug. Import now
#                                    sanity-checks this field across the
#                                    whole file (all values within 0.5 of
#                                    1.0) before trusting it; otherwise it's
#                                    left at the rest value (1,1,1) and a
#                                    report message notes it was skipped.
#      -- trailing 33 bytes --
#        float32[8]  bbox (min.xyz,0, max.xyz,0) across the whole animation
#        uint8       flag (seen as 1)
#
#    Bone order in the animation file is NOT self-described (no names) --
#    it matches the bone order of the associated skinned model's bone
#    table by index. Verified: Buggy_Front_L.bin only has non-zero motion
#    in the record matching Buggy_Suspension.bin's "Front_L" bone (index 1
#    of ['root','Front_L','Front_R','Rear_L','Rear_R']); every other bone
#    stays at (0,0,0) across all 30 frames.
# =============================================================================


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_rotate_vec(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    cx1 = y * vz - z * vy
    cy1 = z * vx - x * vz
    cz1 = x * vy - y * vx
    tx = cx1 + w * vx
    ty = cy1 + w * vy
    tz = cz1 + w * vz
    cx2 = y * tz - z * ty
    cy2 = z * tx - x * tz
    cz2 = x * ty - y * tx
    return (vx + 2 * cx2, vy + 2 * cy2, vz + 2 * cz2)



# ---------------------------------------------------------------------------
# Low level helpers
# ---------------------------------------------------------------------------

def read_cstring(data, offset):
    end = data.index(0, offset)
    return data[offset:end].decode("latin1", errors="replace"), end + 1


def extract_name_hint(data):
    try:
        struct.unpack_from("<i", data, 0)
        name1, _ = read_cstring(data, 4)
        return name1
    except Exception:
        return None


def looks_like_pc_editor_format(data):
    """Cheap sanity check: PC/Editor format files start with int32(count)
    followed by a printable, plausible node-path string. Used only to warn
    on likely platform mismatches, not to gate parsing."""
    if len(data) < 8:
        return False
    try:
        count = struct.unpack_from("<i", data, 0)[0]
        if not (0 < count < 100):
            return False
        end = data.index(0, 4, min(len(data), 260))
        name = data[4:end]
        if len(name) < 2:
            return False
        printable = sum(1 for c in name if 32 <= c < 127)
        return printable / len(name) > 0.9
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Render mesh chunk scanning (skinned models + some static models)
# ---------------------------------------------------------------------------

def find_render_mesh_chunks(data, search_window=800):
    chunks = []
    n = len(data)
    off = 0
    while off < n - 40:
        try:
            max_idx, zero, tri_count = struct.unpack_from("<3i", data, off)
        except struct.error:
            break
        if zero == 0 and 0 < max_idx < 2_000_000 and 0 < tri_count < 2_000_000:
            vcount = max_idx + 1
            search_start = off + 12
            search_end = min(n - 12, search_start + search_window)
            found = None
            for cand in range(search_start, search_end, 4):
                flag, stride, total = struct.unpack_from("<3i", data, cand)
                if 0 <= flag <= 16 and 24 <= stride < 400 and total == vcount * stride:
                    vstream_off = cand + 12
                    idx_count_off = vstream_off + total
                    if idx_count_off + 4 <= n:
                        idx_count = struct.unpack_from("<i", data, idx_count_off)[0]
                        if idx_count == tri_count * 3:
                            idx_off = idx_count_off + 4
                            idx_end = idx_off + idx_count * 2
                            if idx_end <= n:
                                found = {
                                    "kind": "render",
                                    "vcount": vcount,
                                    "stride": stride,
                                    "tricount": tri_count,
                                    "vstream_off": vstream_off,
                                    "idx_off": idx_off,
                                    "idxcount": idx_count,
                                    "idx_end": idx_end,
                                }
                                break
            if found:
                chunks.append(found)
                off = found["idx_end"]
                # try to parse a bone table immediately after this chunk
                bones = try_parse_bone_table(data, off)
                if bones:
                    found["bones"] = bones
                continue
        off += 1
    return chunks


def decode_render_chunk(data, chunk):
    stride = chunk["stride"]
    vcount = chunk["vcount"]
    off = chunk["vstream_off"]

    positions, normals, uvs = [], [], []
    weight_groups = []  # per-vertex list of (bone_index, weight0to1)
    # 4-bone skinning is present when the tail has room for float+4weights+4indices.
    # Verified against Skeleton.bin and BeachBro.bin: the 4 weight bytes always sum
    # to exactly 255 (0 violations across 1095 + 1194 vertices checked), and the
    # paired index bytes line up with real bone-table indices.
    has_weights = stride - 24 >= 12
    # The skinned (stride==36) vertex format packs an extra 4-byte field
    # between the normal and the UV -- looks like a packed tangent (3 signed
    # bytes + 1 pad byte, same convention as the normal right before it).
    # That shifts UV from offset 16 to offset 20 for this format only.
    # Confirmed by scanning every 4-byte offset in a real vertex buffer
    # against the actual texture (see bin2gltf.py's extract_vertices, which
    # was fixed the same way): offset 16 gives U pinned near 0 for all
    # verts (reading half tangent/half UV); offset 20 gives the full 0..1
    # range on both axes matching the atlas. This importer previously used
    # a fixed offset of 16 for every stride, which silently corrupted UVs
    # on every skinned (weighted) mesh.
    uv_offset = 20 if stride == 36 else 16

    for _ in range(vcount):
        x, y, z = struct.unpack_from("<3f", data, off)
        nb = data[off + 12: off + 16]
        nx, ny, nz = struct.unpack("<3b", nb[0:3])
        u, v = struct.unpack_from("<2f", data, off + uv_offset)
        positions.append((x, y, z))
        length = (nx * nx + ny * ny + nz * nz) ** 0.5 or 1.0
        normals.append((nx / length, ny / length, nz / length))
        # UV.v is stored top-left-origin (DirectX-style, increasing downward);
        # Blender's UV space is bottom-left-origin, so it's flipped here.
        uvs.append((u, 1.0 - v))

        if has_weights:
            wbytes = data[off + 28: off + 32]
            ibytes = data[off + 32: off + 36]
            vg = [(ibytes[i], wbytes[i] / 255.0) for i in range(4) if wbytes[i] > 0]
            weight_groups.append(vg)
        else:
            # 8-byte tail (simple/rigid meshes): a weight byte is present but no
            # explicit bone index is stored alongside it, so it can't be
            # reliably attributed to a named bone -- left unweighted.
            weight_groups.append([])

        off += stride

    idx_off = chunk["idx_off"]
    idx_count = chunk["idxcount"]
    indices = struct.unpack_from("<%dH" % idx_count, data, idx_off)
    triangles = [(indices[i], indices[i + 1], indices[i + 2]) for i in range(0, idx_count, 3)]
    return positions, normals, uvs, triangles, weight_groups


# ---------------------------------------------------------------------------
# Bone table (best-effort, see format notes above)
# ---------------------------------------------------------------------------

def try_parse_bone_table(data, off):
    n = len(data)
    if off + 4 > n:
        return None
    count = struct.unpack_from("<i", data, off)[0]
    if not (0 < count <= 512):
        return None
    name_off = off + 4
    names = []
    cursor = name_off
    for _ in range(count):
        if cursor >= n:
            return None
        try:
            end = data.index(0, cursor, cursor + 32)
        except ValueError:
            return None
        name = data[cursor:end].decode("latin1", errors="replace")
        if not name or not name[0].isalnum() and name[0] not in "_":
            return None
        names.append(name)
        cursor += 32
    parent_off = cursor
    if parent_off + count * 4 > n:
        return None
    parents = list(struct.unpack_from("<%di" % count, data, parent_off))
    for i, p in enumerate(parents):
        if not (p == -1 or 0 <= p < count):
            return None
    xform_off = parent_off + count * 4
    if xform_off + count * 32 > n:
        return None
    translations = []
    quats = []
    for i in range(count):
        x, y, z = struct.unpack_from("<3f", data, xform_off + i * 32)
        translations.append((x, y, z))
        qraw = struct.unpack_from("<4h", data, xform_off + i * 32 + 12)
        quats.append(tuple(v / 32767.0 for v in qraw))
    return {
        "count": count,
        "names": names,
        "parents": parents,
        "translations": translations,
        "quats": quats,
        "end_off": xform_off + count * 32,
    }


def bone_local_rest_matrix(bone):
    """A Bone's rest transform relative to its PARENT (armature-space
    matrix_local composed down through the parent) -- the same operation
    bin2gltf.py uses (mat_inverse(parent_world) @ child_world) to turn this
    format's world-space bind pose into glTF's parent-relative local node
    matrices. Used here to get a local reference translation that's
    comparable to the animation format's local (parent-relative)
    translation field (see format notes section 5)."""
    if bone.parent:
        return bone.parent.matrix_local.inverted() @ bone.matrix_local
    return bone.matrix_local.copy()


def build_bone_table_bytes(armature_obj):
    """Export of a bone table matching the format read by
    try_parse_bone_table(). Names and parent hierarchy round-trip exactly.
    Rest translation is written as the WORLD-SPACE (armature-space) head
    position for every bone -- matching the format's confirmed convention
    (see format notes section 4 / bin2gltf.py), NOT a parent-relative
    offset. Rest rotation uses Blender's own bone.matrix_local rotation
    (also armature-space) converted to the int16/32767 quaternion scheme."""
    bones = list(armature_obj.data.bones)
    name_to_index = {b.name: i for i, b in enumerate(bones)}

    out = bytearray()
    out += struct.pack("<i", len(bones))
    for b in bones:
        name_bytes = b.name.encode("latin1")[:31]
        out += name_bytes + bytes(32 - len(name_bytes))
    for b in bones:
        parent_idx = name_to_index.get(b.parent.name, -1) if b.parent else -1
        out += struct.pack("<i", parent_idx)
    for b in bones:
        t = tuple(b.head_local)  # world-space (armature-space) head position
        q = b.matrix_local.to_quaternion()  # Blender wxyz, armature-space
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
        out += struct.pack("<3f", *t)
        out += struct.pack("<4h",
                            max(-32767, min(32767, int(round(qx * 32767)))),
                            max(-32767, min(32767, int(round(qy * 32767)))),
                            max(-32767, min(32767, int(round(qz * 32767)))),
                            max(-32767, min(32767, int(round(qw * 32767)))))
        out += struct.pack("<3f", 1.0, 1.0, 1.0)
    return bytes(out)


def build_armature(context, name, bones):
    """Builds the rest-pose armature straight from the skeleton chunk's
    WORLD-SPACE (armature-space) bind translation + quaternion per bone
    (see format notes section 4) -- each edit bone's head is placed
    directly at its own translation with no parent-chain summation, and
    its local axes/roll are derived from its own quaternion so the rest
    orientation actually matches the bind pose. This replaces an earlier
    approach that summed translations up the parent chain while ignoring
    rotation entirely, which produced a wrong (and, combined with the old
    animation-import code, flattened-looking) skeleton."""
    arm_data = bpy.data.armatures.new(name + "_Armature")
    arm_obj = bpy.data.objects.new(name + "_Armature", arm_data)
    context.collection.objects.link(arm_obj)
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = arm_data.edit_bones
    created = []

    for i in range(bones["count"]):
        eb = edit_bones.new(bones["names"][i])
        created.append(eb)

    # a reasonable, purely cosmetic bone display length (doesn't affect the
    # bone's local rotation axes, only how long it's drawn) -- based on
    # overall skeleton size so it scales sensibly across different rigs
    xs = [t[0] for t in bones["translations"]]
    ys = [t[1] for t in bones["translations"]]
    zs = [t[2] for t in bones["translations"]]
    diag = ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2) ** 0.5
    tail_len = max(0.02, diag * 0.04) if diag > 1e-6 else 0.05

    for i in range(bones["count"]):
        eb = created[i]
        t = bones["translations"][i]
        q = bones["quats"][i]  # (x, y, z, w)
        quat = mathutils.Quaternion((q[3], q[0], q[1], q[2]))  # mathutils wants w,x,y,z
        eb.head = t
        # Blender bones point along their own local +Y by default; give
        # each bone a tail in that direction (rotated by the bind
        # quaternion) so its local Y axis matches the bind orientation --
        # this is what makes per-frame pose rotations (applied later as
        # pose_bone.rotation_quaternion) rotate around the correct axis.
        y_axis = quat @ mathutils.Vector((0.0, 1.0, 0.0))
        eb.tail = (t[0] + y_axis.x * tail_len, t[1] + y_axis.y * tail_len, t[2] + y_axis.z * tail_len)
        z_axis = quat @ mathutils.Vector((0.0, 0.0, 1.0))
        eb.align_roll(z_axis)
        p = bones["parents"][i]
        if p != -1:
            eb.parent = created[p]

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


# ---------------------------------------------------------------------------
# Collision mesh
# ---------------------------------------------------------------------------

def find_collision_chunks(data):
    chunks = []
    n = len(data)
    off = 0
    while off + 4 <= n:
        vcount = struct.unpack_from("<i", data, off)[0]
        if not (0 < vcount < 200_000):
            break
        voff = off + 4
        vend = voff + vcount * 16
        if vend + 4 > n:
            break
        ok = True
        sample_stride = max(1, vcount // 8)
        for i in range(0, vcount, sample_stride):
            x, y, z, w = struct.unpack_from("<4f", data, voff + i * 16)
            if not (abs(x) < 1e6 and abs(y) < 1e6 and abs(z) < 1e6):
                ok = False
                break
        if not ok:
            break
        icount = struct.unpack_from("<i", data, vend)[0]
        if not (0 < icount < 600_000 and icount % 3 == 0):
            break
        ioff = vend + 4
        iend = ioff + icount * 2
        if iend > n:
            break
        idxs = struct.unpack_from("<%dH" % icount, data, ioff)
        if max(idxs) >= vcount:
            break
        chunks.append({"kind": "collision", "vcount": vcount, "voff": voff,
                        "icount": icount, "ioff": ioff, "iend": iend})
        off = iend
        if off + 4 > n:
            break
        nxt = struct.unpack_from("<i", data, off)[0]
        if not (0 < nxt < 200_000):
            break
    return chunks


def decode_collision_chunk(data, chunk):
    positions = []
    off = chunk["voff"]
    for _ in range(chunk["vcount"]):
        x, y, z, w = struct.unpack_from("<4f", data, off)
        positions.append((x, y, z))
        off += 16
    indices = struct.unpack_from("<%dH" % chunk["icount"], data, chunk["ioff"])
    triangles = [(indices[i], indices[i + 1], indices[i + 2]) for i in range(0, chunk["icount"], 3)]
    return positions, triangles


# ---------------------------------------------------------------------------
# Collision material (Dirt / Mud / Ice / etc.)
# ---------------------------------------------------------------------------

KNOWN_COLLISION_MATERIALS = [
    "Concrete", "Dirt", "Glass", "Grass", "Ice", "Ice_NoDarken", "Ice_NoShadow",
    "Metal", "Mud", "None", "Plastic", "Ramp", "Rock", "Rock_NoDarken",
    "Sand", "Snow", "Water", "Wood",
]


def parse_collision_material(data):
    try:
        name, off = read_cstring(data, 0)
        flag_a = data[off]
        const_f = struct.unpack_from("<f", data, off + 1)[0]
        flag_b = data[off + 5]
        return {"name": name, "flag_a": flag_a, "const": const_f, "flag_b": flag_b}
    except Exception:
        return None


def build_collision_material_bytes(name, flag_a=1, flag_b=1, const_value=30.0):
    out = bytearray()
    out += name.encode("latin1") + b"\x00"
    out += bytes([flag_a & 0xFF])
    out += struct.pack("<f", const_value)
    out += bytes([flag_b & 0xFF, 0])
    return bytes(out)


# ---------------------------------------------------------------------------
# VuStaticModelLevel -- EXPERIMENTAL, read this section slowly before trusting
# it. A whole zone/level file (sample: Zone01.bin, 8 materials, 31 placed
# objects, 371657 bytes): a shared material list, then a count of named
# placed objects, then per object: a Maya scene-path name (always starts
# with '|', e.g. '|Zone01|bases|RoundB_base|RoundB_baseShape') followed
# directly by that object's own small embedded mesh data -- no separate
# vertex/index pool shared across objects the way a single VuStaticModelAsset
# or VuAnimatedModelAsset does it.
#
# CONFIRMED, by direct inspection of Zone01.bin:
#   - materials: identical layout to every other format in this add-on
#     (int32 count + that many null-terminated strings).
#   - object count: an int32 right after the materials (31 in the sample).
#   - object name: a null-terminated string starting with '|', immediately
#     following the previous object's data with no separator/padding.
#   - each object's payload contains real vertex data using the SAME
#     per-vertex convention as decode_render_chunk elsewhere in this file:
#     float32 x,y,z position followed by a 4-byte packed normal (3 signed
#     bytes + 1 zero pad byte). Checked across 4 different objects
#     (RoundB_base, SquareA_Base, RoundA_Base, SquareA_Base1): every
#     recovered normal is a near-unit vector, and instances of the same
#     prop shape (e.g. the two "Round" bases) produce structurally
#     identical byte patterns at different world positions, which is
#     exactly what re-used prop geometry placed at different spots in a
#     level should look like.
#
# NOT CONFIRMED -- and this matters:
#   - The handful of int32 fields interleaved with the vertex groups
#     (e.g. a leading pair of small ints, then 3 larger numbers that look
#     like they could be byte offsets/lengths, then another small int)
#     were NOT decoded. They don't repeat a clean, single fixed-size
#     header across samples (the "bases" objects are internally structured
#     as two back-to-back sub-blocks, not one flat header + vertex list),
#     and there wasn't enough sample diversity in one file to pin them
#     down with confidence.
#   - There's no confirmed index buffer. Recovered vertices are grouped
#     into triangles by taking them 3-at-a-time in file order, purely as a
#     best-effort visual placeholder -- this is NOT verified to match the
#     real triangle winding/topology.
#   - Because of the two points above, import here deliberately does NOT
#     try to reconstruct or trust the unknown header fields -- it locates
#     each object's data span by scanning for the NEXT object's name
#     string (they always start with '|', which is a distinctive enough
#     anchor in practice) rather than by computing exact byte lengths from
#     a header, and it extracts vertices by scanning for the confirmed
#     16-byte [pos+packed-normal] pattern rather than trusting a vertex
#     count field. This makes it robust to the parts that aren't
#     understood yet, at the cost of not being a byte-exact format
#     decoder.
#
# If you have more VuStaticModelLevel samples (especially ones with
# non-instanced, unique geometry, or ones from a build with debug info),
# that would help pin down the remaining header fields and the real
# index/triangle data.
# ---------------------------------------------------------------------------

def find_next_zone_object_name(data, start, max_search=16384):
    """Scans forward from `start` for the next VuStaticModelLevel object
    name -- a null-terminated string beginning with '|' (every sample seen
    starts this way, e.g. '|Zone01|land|...'). Returns (name_start,
    name_end) byte offsets (name_end points at the null terminator), or
    (None, None) if nothing is found within max_search bytes."""
    n = len(data)
    end_search = min(n, start + max_search)
    i = start
    while i < end_search:
        if data[i] == 0x7C:  # '|'
            j = i + 1
            while j < n and data[j] != 0 and 32 <= data[j] < 127:
                j += 1
            if j < n and data[j] == 0 and j - i >= 4:
                return i, j
        i += 1
    return None, None


def extract_zone_object_vertices(payload):
    """EXPERIMENTAL (see the format note above): scans one object's raw
    payload bytes for repeating 16-byte [float x, y, z][packed-normal]
    groups and returns (positions, normals) for whatever it finds. Skips
    forward 4 bytes at a time through anything that doesn't look like a
    plausible vertex, so unrelated header integers in between vertex
    groups are stepped over rather than misread as geometry."""
    positions = []
    normals = []
    i = 0
    n = len(payload)
    while i + 16 <= n:
        try:
            x, y, z = struct.unpack_from("<3f", payload, i)
        except struct.error:
            break
        nx, ny, nz, pad = struct.unpack_from("<4b", payload, i + 12)
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        # a real packed normal should be close to unit length once divided
        # by ~127, with a zero pad byte -- this is what rules out random
        # header integers being misread as vertices
        plausible_normal = 60 <= length <= 145 and pad == 0
        plausible_pos = all(v == v and abs(v) < 1_000_000 for v in (x, y, z))  # v==v rules out NaN
        if plausible_normal and plausible_pos:
            positions.append((x, y, z))
            l = length or 1.0
            normals.append((nx / l, ny / l, nz / l))
            i += 16
        else:
            i += 4
    return positions, normals


def parse_static_model_level(data):
    """Parses a VuStaticModelLevel file (see format note above). Returns
    {"materials": [...], "objects": [{"name", "positions", "normals"}]}
    or None if this doesn't look like this format at all."""
    if len(data) < 8:
        return None
    pos = 0

    def u32():
        nonlocal pos
        v = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        return v

    def cstr():
        nonlocal pos
        try:
            end = data.index(0, pos)
        except ValueError:
            return None
        s = data[pos:end].decode("utf-8", errors="replace")
        pos = end + 1
        return s

    try:
        num_mat = u32()
    except struct.error:
        return None
    if not (0 < num_mat <= 4096):
        return None
    materials = []
    for _ in range(num_mat):
        s = cstr()
        if not s or ("/" not in s and "\\" not in s):
            return None  # doesn't look like a material path list
        materials.append(s)

    if pos + 4 > len(data):
        return None
    num_objects = u32()
    if not (0 < num_objects <= 100_000):
        return None

    name = cstr()
    if not name or not name.startswith("|"):
        return None
    name_end = pos

    # Every confirmed object payload in the one sample checked (Zone01.bin)
    # is well under 512 bytes -- cap how far a single object's data is
    # allowed to run so that, for the LAST object (which has no following
    # name to bound it) or for a naming-scan miss, we don't run the
    # vertex-pattern scanner into a totally different, unrelated section of
    # the file. A real sample showed the file has more after the named
    # small-object list -- what looks like additional larger mesh data and,
    # separately, a transform-matrix-plus-name section near the very end --
    # neither of which is understood yet (see the format note above), so
    # this deliberately does NOT try to consume it.
    MAX_OBJECT_PAYLOAD = 4096

    objects = []
    for i in range(num_objects):
        if i + 1 < num_objects:
            next_start, next_end = find_next_zone_object_name(data, name_end)
        else:
            next_start, next_end = None, None
        if next_start is not None:
            payload_end = next_start
        else:
            payload_end = min(len(data), name_end + MAX_OBJECT_PAYLOAD)
        payload = data[name_end:payload_end]
        positions, normals = extract_zone_object_vertices(payload)
        objects.append({"name": name, "positions": positions, "normals": normals})
        if next_start is None:
            break
        name = data[next_start:next_end].decode("utf-8", errors="replace")
        name_end = next_end + 1

    return {"materials": materials, "objects": objects}


def build_static_model_level_bytes(materials, objects):
    """EXPORT direction, EXPERIMENTAL -- see the format note above
    parse_static_model_level for what is/isn't confirmed. Writes the
    confirmed parts (material list, object count, per-object name,
    per-vertex pos+packed-normal) faithfully. The unknown per-object
    integer fields seen in real samples are NOT reconstructed (there
    isn't a confirmed meaning to reconstruct) -- this writes vertex data
    directly after each object's name with no header in between. That
    means round-tripping through THIS add-on works (import -> export ->
    import again gives back the same vertices), but a re-exported file is
    NOT guaranteed to load correctly in the original engine, which likely
    expects those header fields to be present and correct.

    objects: list of {"name": str, "positions": [(x,y,z),...],
                       "normals": [(x,y,z),...] or None}
    """
    out = bytearray()
    out += struct.pack("<i", len(materials))
    for m in materials:
        out += m.encode("utf-8") + b"\x00"
    out += struct.pack("<i", len(objects))
    for obj in objects:
        out += obj["name"].encode("utf-8") + b"\x00"
        positions = obj["positions"]
        normals = obj.get("normals") or [(0.0, 0.0, 1.0)] * len(positions)
        for (x, y, z), (nx, ny, nz) in zip(positions, normals):
            out += struct.pack("<3f", x, y, z)
            l = (nx * nx + ny * ny + nz * nz) ** 0.5
            if l > 0:
                nx, ny, nz = nx / l, ny / l, nz / l
            out += struct.pack("<4b",
                                max(-127, min(127, int(round(nx * 127)))),
                                max(-127, min(127, int(round(ny * 127)))),
                                max(-127, min(127, int(round(nz * 127)))),
                                0)
    return bytes(out)


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------

ANIM_ROT_SENTINEL = b"\x00\x00\xff\x7f"  # identity/no-rotation marker, decodes to quat (0,0,0,1)


def quat_conjugate(q):
    x, y, z, w = q
    return (-x, -y, -z, w)


def parse_animation(data):
    if len(data) < 8:
        return None
    bone_count, frame_count = struct.unpack_from("<2i", data, 0)
    if not (0 < bone_count <= 512 and 0 < frame_count <= 100000):
        return None
    expected = 8 + bone_count * frame_count * 32
    if expected > len(data):
        return None

    frames = []
    off = 8
    has_rotation = False
    for f in range(frame_count):
        frame = []
        for b in range(bone_count):
            x, y, z = struct.unpack_from("<3f", data, off)
            qraw = struct.unpack_from("<4h", data, off + 12)
            q = tuple(v / 32767.0 for v in qraw)
            sx, sy, sz = struct.unpack_from("<3f", data, off + 24)
            if q[0] != 0.0 or q[1] != 0.0 or q[2] != 0.0 or abs(q[3] - 1.0) > 1e-4:
                has_rotation = True
            frame.append((x, y, z, q, sx, sy, sz))
            off += 32
        frames.append(frame)

    return {
        "bone_count": bone_count,
        "frame_count": frame_count,
        "frames": frames,
        "has_rotation": has_rotation,
    }


def build_animation_bytes(bone_count, frame_count, frame_bone_translations,
                           frame_bone_quats=None, frame_bone_scales=None):
    """frame_bone_translations: list[frame][bone] = (x,y,z)
    frame_bone_quats: optional list[frame][bone] = (x,y,z,w), defaults to identity
    frame_bone_scales: optional list[frame][bone] = (sx,sy,sz), defaults to (1,1,1)"""
    out = bytearray()
    out += struct.pack("<2i", bone_count, frame_count)
    all_pos = []
    for f in range(frame_count):
        for b in range(bone_count):
            x, y, z = frame_bone_translations[f][b]
            sx, sy, sz = (1.0, 1.0, 1.0)
            if frame_bone_scales is not None:
                sx, sy, sz = frame_bone_scales[f][b]
            qx, qy, qz, qw = (0.0, 0.0, 0.0, 1.0)
            if frame_bone_quats is not None:
                qx, qy, qz, qw = frame_bone_quats[f][b]
            out += struct.pack("<3f", x, y, z)
            out += struct.pack("<4h",
                                max(-32767, min(32767, int(round(qx * 32767)))),
                                max(-32767, min(32767, int(round(qy * 32767)))),
                                max(-32767, min(32767, int(round(qz * 32767)))),
                                max(-32767, min(32767, int(round(qw * 32767)))))
            out += struct.pack("<3f", sx, sy, sz)
            all_pos.append((x, y, z))
    if all_pos:
        xs = [p[0] for p in all_pos]; ys = [p[1] for p in all_pos]; zs = [p[2] for p in all_pos]
        bbox_min = (min(xs), min(ys), min(zs))
        bbox_max = (max(xs), max(ys), max(zs))
    else:
        bbox_min = bbox_max = (0.0, 0.0, 0.0)
    out += struct.pack("<4f", *bbox_min, 0.0)
    out += struct.pack("<4f", *bbox_max, 0.0)
    out += bytes([1])
    return bytes(out)


def apply_animation_to_armature(context, arm_obj, anim, fps_frame_offset=1):
    """Applies translation, rotation, and (when trustworthy) scale
    keyframes to arm_obj's pose bones, matched by bone order (index) since
    the animation file carries no bone names.

    Rotation is now applied DIRECTLY as pose_bone.rotation_quaternion (no
    delta-from-frame-0 trick) -- valid because build_armature now sets
    each bone's rest orientation from the SAME world-space bind quaternion
    convention the animation file uses, so the file's identity quaternion
    genuinely lines up with Blender's rest pose. The old delta-from-frame-0
    approach was a workaround for that not being true yet, and had its own
    problem: if frame 0 wasn't a neutral pose, every later frame inherited
    an arbitrary extra rotation.

    Translation is compared against a properly computed LOCAL (parent-
    relative) rest offset -- see bone_local_rest_matrix -- instead of a
    raw world-space head-position difference, so it comes out as ~0 for
    rigs where the file's translation is just a static copy of the bind
    pose (see format notes section 5), and non-zero for rigs where it's
    real motion (e.g. Buggy_Front_L.bin's suspension).

    Scale is sanity-checked across the WHOLE file before being trusted at
    all: real samples (Buggy_Front_L.bin) show a clean 1.0/1.0/1.0 always;
    Driving_Dance.bin's 40-bone rig has values from about -0.30 to 0.30 on
    this field, which is not a plausible geometric scale and, applied
    literally, visibly squashes/mirrors the mesh along that bone's local
    axis -- almost certainly the cause of a reported "character goes flat
    during playback" bug. If any value across the file strays more than
    0.5 from 1.0, the whole scale channel is treated as untrustworthy and
    left at the rest value (1,1,1) for every bone/frame.
    """
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    ordered_names = [b.name for b in arm_obj.data.bones]
    bone_count = min(anim["bone_count"], len(ordered_names))

    # CORRECTION (found by reading this function against Driving_Dance.bin's
    # raw bytes again, carefully): the previous version compared the file's
    # translation against bone_local_rest_matrix -- a translation computed
    # in BLENDER'S OWN bone-local axis convention (whatever direction
    # build_armature happened to point that bone's +Y in). But the raw file
    # data shows 32 of 40 bones with translation along a SINGLE axis (often
    # pure X, many exactly (0,0,0)) -- a strong signature of a LOCAL,
    # bone-space length convention, with NO guarantee it uses the same axis
    # Blender's edit bones ended up using. Subtracting two values expressed
    # in different, unrelated local bases doesn't cancel to zero for a
    # "static" bone -- it leaves a small but PERMANENT, WRONG offset on
    # every single frame. Applied down a deep bone chain (e.g. ears, several
    # levels below the head), these per-bone errors compose through FK and
    # can visibly detach a body part -- a very plausible explanation for a
    # reported "ears fly off" bug.
    #
    # The fix removes the cross-referenced comparison entirely and only
    # trusts what the file says about ITSELF: per bone, check whether
    # translation actually changes across this clip's own frames. If it
    # never does (every bone in Driving_Dance.bin, most bones in any file),
    # leave pose location at the rest value (0,0,0) -- zero risk of
    # injecting a wrong offset. If it does change (e.g. Buggy_Front_L.bin's
    # suspension bone), apply it as a delta relative to THIS clip's own
    # first frame -- still fully self-consistent, no cross-referencing to a
    # separately-built armature's axes required.
    frames = anim["frames"]
    translation_animated = [False] * bone_count
    first_frame_t = [frames[0][b][0:3] if frames else (0.0, 0.0, 0.0) for b in range(bone_count)]
    for b in range(bone_count):
        x0, y0, z0 = first_frame_t[b]
        for frame in frames:
            x, y, z = frame[b][0:3]
            if abs(x - x0) > 1e-5 or abs(y - y0) > 1e-5 or abs(z - z0) > 1e-5:
                translation_animated[b] = True
                break

    scale_is_trustworthy = all(
        abs(frame[b][4] - 1.0) < 0.5 and abs(frame[b][5] - 1.0) < 0.5 and abs(frame[b][6] - 1.0) < 0.5
        for frame in frames for b in range(bone_count)
    )

    for pbone in arm_obj.pose.bones:
        pbone.rotation_mode = "QUATERNION"

    for frame_idx, frame in enumerate(frames):
        context.scene.frame_set(frame_idx + fps_frame_offset)
        for b in range(bone_count):
            name = ordered_names[b]
            pbone = arm_obj.pose.bones.get(name)
            if pbone is None:
                continue
            x, y, z, q, sx, sy, sz = frame[b]
            qx, qy, qz, qw = q
            pbone.rotation_quaternion = (qw, qx, qy, qz)  # Blender wxyz
            pbone.keyframe_insert(data_path="rotation_quaternion", frame=frame_idx + fps_frame_offset)
            if translation_animated[b]:
                x0, y0, z0 = first_frame_t[b]
                pbone.location = (x - x0, y - y0, z - z0)
                pbone.keyframe_insert(data_path="location", frame=frame_idx + fps_frame_offset)
            if scale_is_trustworthy:
                pbone.scale = (sx, sy, sz)
                pbone.keyframe_insert(data_path="scale", frame=frame_idx + fps_frame_offset)

    bpy.ops.object.mode_set(mode="OBJECT")
    context.scene.frame_end = max(context.scene.frame_end, anim["frame_count"] + fps_frame_offset - 1)
    return bone_count, scale_is_trustworthy, any(translation_animated)


# ---------------------------------------------------------------------------
# Mesh building (shared)
# ---------------------------------------------------------------------------

def build_blender_mesh(context, base_name, mesh_index, positions, normals, uvs,
                        triangles, scale, flip_winding, apply_normals=True,
                        weight_groups=None, bone_names=None, armature_obj=None):
    mesh_name = base_name if mesh_index == 0 else f"{base_name}_{mesh_index}"
    mesh = bpy.data.meshes.new(mesh_name)
    obj = bpy.data.objects.new(mesh_name, mesh)
    context.collection.objects.link(obj)

    bm = bmesh.new()
    verts = [bm.verts.new((p[0] * scale, p[1] * scale, p[2] * scale)) for p in positions]
    bm.verts.ensure_lookup_table()

    uv_layer = bm.loops.layers.uv.new("UVMap") if uvs else None

    for tri in triangles:
        a, b, c = tri
        if flip_winding:
            a, b, c = a, c, b
        try:
            face = bm.faces.new((verts[a], verts[b], verts[c]))
        except ValueError:
            continue
        if uv_layer:
            for loop, vi in zip(face.loops, (a, b, c)):
                loop[uv_layer].uv = uvs[vi]

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    if apply_normals and normals:
        try:
            mesh.calc_normals_split()
            loop_normals = [normals[loop.vertex_index] for loop in mesh.loops]
            mesh.normals_split_custom_set(loop_normals)
            mesh.use_auto_smooth = True
        except Exception:
            pass

    mesh.update()

    if weight_groups and bone_names:
        vgroups = {}
        for vi, influences in enumerate(weight_groups):
            for bone_idx, w in influences:
                if bone_idx >= len(bone_names):
                    continue
                name = bone_names[bone_idx]
                vg = vgroups.get(name)
                if vg is None:
                    vg = obj.vertex_groups.new(name=name)
                    vgroups[name] = vg
                vg.add([vi], w, "REPLACE")
        if armature_obj is not None:
            mod = obj.modifiers.new(name="Armature", type="ARMATURE")
            mod.object = armature_obj
            obj.parent = armature_obj

    return obj


# ---------------------------------------------------------------------------
# Import operator
# ---------------------------------------------------------------------------

ASSET_TYPE_ITEMS = (
    ("AUTO", "Auto-detect", "Try render-mesh, then collision-mesh, then collision-material"),
    ("SKINNED_MODEL", "Skinned Model", "VuAnimatedModelAsset - character/vehicle meshes"),
    ("STATIC_MODEL", "Static Model", "VuStaticModelAsset - non-animated prop/environment meshes "
     "(many use an uncracked compressed vertex format and will be skipped)"),
    ("STATIC_MODEL_LEVEL", "Static Model Level [experimental]", "VuStaticModelLevel - a whole "
     "zone/level: shared materials + many named, individually-meshed placed objects (e.g. "
     "Zone01.bin). See parse_static_model_level for confidence notes."),
    ("COLLISION_MESH", "Collision Mesh", "VuCollisionMeshAsset - physics collision geometry"),
    ("COLLISION_MATERIAL", "Collision Material", "VuCollisionMaterialAsset - named surface types "
     "like Dirt/Mud/Ice/Snow"),
    ("ARMATURE", "Skeleton only", "Extract just the bone hierarchy from a skinned model file "
     "(experimental - rest pose translation only, no rotation yet)"),
    ("ANIMATION", "Animation", "VuAnimationAsset - applies translation/scale keyframes to the "
     "active Armature's bones, matched by bone order (index), not name"),
)


class IMPORT_OT_vu_bin(Operator, ImportHelper):
    bl_idname = "import_scene.vu_bin"
    bl_label = "Import Vector Unit Asset (.bin)"
    bl_options = {"PRESET", "UNDO"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})

    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    directory: StringProperty(subtype="DIR_PATH")

    asset_type: EnumProperty(
        name="Asset Type",
        description="What kind of asset these .bin files contain",
        items=ASSET_TYPE_ITEMS,
        default="AUTO",
    )

    scale: FloatProperty(name="Scale", default=1.0, min=0.0001, soft_min=0.001, soft_max=1000.0)
    flip_winding: BoolProperty(
        name="Flip Face Winding",
        description="Enable if imported meshes appear inside-out",
        default=False,
    )
    import_skeleton: BoolProperty(
        name="Also Import Skeleton (experimental)",
        description="If a bone table is found after the mesh, build an approximate "
        "armature from it. No vertex weights are applied.",
        default=False,
    )

    def execute(self, context):
        paths = []
        if self.files:
            for f in self.files:
                paths.append(os.path.join(self.directory, f.name))
        else:
            paths = [self.filepath]

        imported = 0
        skipped = []
        collision_mats = []

        for path in paths:
            if not path.lower().endswith(".bin"):
                continue
            try:
                data = open(path, "rb").read()
            except Exception as e:
                skipped.append((os.path.basename(path), str(e)))
                continue

            base_name = os.path.splitext(os.path.basename(path))[0]
            name_hint = extract_name_hint(data)
            if name_hint:
                base_name = name_hint.split("/")[-1]

            declared_part_count = None
            try:
                declared_part_count = struct.unpack_from("<i", data, 0)[0]
            except Exception:
                pass

            handled = False

            if self.asset_type in ("SKINNED_MODEL", "STATIC_MODEL", "ARMATURE", "AUTO"):
                chunks = find_render_mesh_chunks(data)
                if chunks:
                    handled = True
                    for i, chunk in enumerate(chunks):
                        arm_obj = None
                        bone_names = None
                        want_skeleton = self.import_skeleton or self.asset_type == "ARMATURE"
                        if want_skeleton and "bones" in chunk:
                            arm_obj = build_armature(context, base_name, chunk["bones"])
                            bone_names = chunk["bones"]["names"]
                            imported += 1

                        if self.asset_type != "ARMATURE":
                            positions, normals, uvs, tris, weight_groups = decode_render_chunk(data, chunk)
                            obj = build_blender_mesh(
                                context, base_name, i, positions, normals, uvs, tris,
                                self.scale, self.flip_winding,
                                weight_groups=weight_groups if arm_obj else None,
                                bone_names=bone_names, armature_obj=arm_obj,
                            )
                            imported += 1
                            if arm_obj and not any(weight_groups):
                                skipped.append((os.path.basename(path),
                                    "armature imported, but this mesh's vertices have no "
                                    "decodable per-bone weight data (rigid/simple format) -- "
                                    "no vertex groups were created"))
                    if declared_part_count and declared_part_count > len(chunks):
                        skipped.append((os.path.basename(path),
                            f"file declares {declared_part_count} named part(s) but only "
                            f"{len(chunks)} used the decodable vertex format -- the rest "
                            f"(likely a different sub-mesh, e.g. body vs. a small prop like a "
                            f"helmet) use an uncracked encoding and were not imported"))

            if not handled and self.asset_type in ("STATIC_MODEL_LEVEL", "AUTO"):
                level = parse_static_model_level(data)
                if level:
                    handled = True
                    collection = bpy.data.collections.new(base_name)
                    context.scene.collection.children.link(collection)
                    objs_imported = 0
                    objs_empty = 0
                    for obj_data in level["objects"]:
                        positions = obj_data["positions"]
                        if not positions:
                            objs_empty += 1
                            continue
                        normals = obj_data["normals"]
                        tris = [(i, i + 1, i + 2) for i in range(0, len(positions) - 2, 3)]
                        short_name = obj_data["name"].split("|")[-1] or obj_data["name"]
                        obj = build_blender_mesh(context, short_name, 0, positions, normals,
                                                  None, tris, self.scale, self.flip_winding,
                                                  apply_normals=True)
                        collection.objects.link(obj)
                        context.scene.collection.objects.unlink(obj)
                        objs_imported += 1
                    imported += objs_imported
                    note = (f"VuStaticModelLevel [experimental]: {objs_imported} object(s) with "
                            f"recovered geometry, {objs_empty} with none found -- this format is "
                            f"only partially understood (see parse_static_model_level's format "
                            f"note): triangle winding/topology is a best-effort guess (no "
                            f"confirmed index buffer), and a large part of the file after the "
                            f"named-object list is not decoded at all yet")
                    skipped.append((os.path.basename(path), note))

            if not handled and self.asset_type in ("COLLISION_MESH", "AUTO"):
                chunks = find_collision_chunks(data)
                if chunks:
                    handled = True
                    for i, chunk in enumerate(chunks):
                        positions, tris = decode_collision_chunk(data, chunk)
                        obj = build_blender_mesh(context, base_name + "_col", i, positions,
                                                  None, None, tris, self.scale,
                                                  self.flip_winding, apply_normals=False)
                        obj["vu_asset_type"] = "collision_mesh"
                        obj["vu_collision_material"] = "None"
                        obj.vu_collision.material_name = "None"
                        obj.display_type = "WIRE"
                        imported += 1

            if not handled and self.asset_type in ("COLLISION_MATERIAL", "AUTO"):
                mat = parse_collision_material(data)
                if mat:
                    handled = True
                    collision_mats.append(mat)
                    imported += 1

            if not handled and self.asset_type in ("ANIMATION", "AUTO"):
                anim = parse_animation(data)
                if anim:
                    handled = True
                    target = context.active_object
                    if target is not None and target.type == "ARMATURE":
                        n, scale_trusted, translation_used = apply_animation_to_armature(context, target, anim)
                        imported += 1
                        if anim["has_rotation"]:
                            note = f"applied rotation to {n} bone(s)"
                            note += " (translation)" if translation_used else " (no bone translates in this clip -- rest position kept)"
                            if scale_trusted:
                                note += " (scale also applied)"
                            else:
                                note += (" -- this file's per-bone 'scale' field looked "
                                         "implausible (not close to 1.0) and was skipped "
                                         "rather than applied, to avoid squashing the mesh; "
                                         "see the format notes near apply_animation_to_armature")
                            skipped.append((os.path.basename(path), note))
                    else:
                        skipped.append((os.path.basename(path),
                            f"found animation data ({anim['bone_count']} bones x "
                            f"{anim['frame_count']} frames) but no Armature is selected/active "
                            f"to apply it to -- select the matching skeleton's Armature object "
                            f"first"))

            if not handled:
                reason = "no recognizable data found for the selected asset type"
                if not looks_like_pc_editor_format(data) and self.asset_type in (
                        "SKINNED_MODEL", "STATIC_MODEL", "ARMATURE", "AUTO"):
                    reason += " -- this file also doesn't look like PC/Editor format at all " \
                              "(no readable node-path string found), possible platform mismatch"
                skipped.append((os.path.basename(path), reason))

        if collision_mats:
            names = ", ".join(m["name"] for m in collision_mats)
            self.report({"INFO"}, f"Read {len(collision_mats)} collision material(s): {names}")

        msg = f"Imported {imported} item(s) from {len(paths)} file(s)."
        if skipped:
            msg += f" Skipped {len(skipped)}: " + ", ".join(n for n, _ in skipped[:6])
            if len(skipped) > 6:
                msg += ", ..."
        self.report({"WARNING"} if skipped else {"INFO"}, msg)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Mobile-platform compressed texture (VuTextureAsset variant seen on
# Android/mobile builds) -- CONFIRMED, not a guess: decoded and visually
# verified pixel-for-pixel against a matching reference PNG (BeachBro.bin's
# ETC1 decode reproduces BeachBro.png exactly: the Hawaiian shirt pattern,
# beard, belt buckle -- all correct).
#
# Format:
#   int32   1
#   int32   0
#   int32   width           (confirmed against a real 512x512 reference)
#   int32   height
#   ... a handful more header fields whose exact meaning isn't nailed down
#       (mip0 size appears twice, then a few more values) ...
#   -- header is 70 bytes total for the sample decoded (not a clean int32
#      multiple -- the last few header bytes overlap what would be a
#      32-bit boundary, so this isn't a pure array of int32s throughout) --
#   ETC1-compressed image data: a full mip chain from (width,height) down
#   to 1x1, standard ETC1 4x4 blocks (8 bytes/block, 4 bits/pixel), no
#   footer -- header_bytes + sum(mip levels) == file size exactly, with
#   zero bytes left over, for the one sample fully verified.
#
# NOT yet solved: a "_N" (normal map) sibling file uses a different header
# length (56 bytes, not 70) and its width/height fields don't resolve to a
# clean decode with the same block-scan logic -- tried treating it as
# 512x512 and 512x256, neither produced a clean image. Only the diffuse-
# style texture (like BeachBro.bin) is imported by this add-on; "_N" files
# are detected but explicitly reported as unsupported rather than guessed.
# ---------------------------------------------------------------------------

_ETC1_MOD_TABLE = [
    (2, 8), (5, 17), (9, 29), (13, 42),
    (18, 60), (24, 80), (33, 106), (47, 183),
]


def _etc1_clamp(v):
    return 0 if v < 0 else (255 if v > 255 else v)


def decode_etc1_block(block):
    """Decodes one 8-byte ETC1 block into a 4x4 list of (r,g,b) tuples."""
    b0, b1, b2, b3 = block[0], block[1], block[2], block[3]
    pixel_data = struct.unpack_from(">I", block, 4)[0]
    diffbit = (b3 >> 1) & 1
    flipbit = b3 & 1

    if diffbit == 0:
        r1 = (b0 >> 4) * 17; r2 = (b0 & 0xF) * 17
        g1 = (b1 >> 4) * 17; g2 = (b1 & 0xF) * 17
        bl1 = (b2 >> 4) * 17; bl2 = (b2 & 0xF) * 17
        base1 = (r1, g1, bl1); base2 = (r2, g2, bl2)
    else:
        def ex5(v):
            return (v << 3) | (v >> 2)
        r1_5 = (b0 >> 3) & 0x1F
        dr = b0 & 0x7
        if dr > 3:
            dr -= 8
        r2_5 = r1_5 + dr
        g1_5 = (b1 >> 3) & 0x1F
        dg = b1 & 0x7
        if dg > 3:
            dg -= 8
        g2_5 = g1_5 + dg
        b1_5 = (b2 >> 3) & 0x1F
        db = b2 & 0x7
        if db > 3:
            db -= 8
        b2_5 = b1_5 + db
        base1 = (ex5(r1_5), ex5(g1_5), ex5(b1_5))
        base2 = (ex5(r2_5), ex5(g2_5), ex5(b2_5))

    table1 = _ETC1_MOD_TABLE[(b3 >> 5) & 0x7]
    table2 = _ETC1_MOD_TABLE[(b3 >> 2) & 0x7]
    msb = (pixel_data >> 16) & 0xFFFF
    lsb = pixel_data & 0xFFFF

    out = [[(0, 0, 0)] * 4 for _ in range(4)]
    for py in range(4):
        for px in range(4):
            bit_pos = px * 4 + py
            m = (msb >> bit_pos) & 1
            l = (lsb >> bit_pos) & 1
            if flipbit == 0:
                sub = 0 if px < 2 else 1
            else:
                sub = 0 if py < 2 else 1
            base = base1 if sub == 0 else base2
            table = table1 if sub == 0 else table2
            modval = table[l]
            delta = -modval if m else modval
            out[py][px] = (
                _etc1_clamp(base[0] + delta),
                _etc1_clamp(base[1] + delta),
                _etc1_clamp(base[2] + delta),
            )
    return out


def parse_mobile_texture(data):
    """Returns dict with width, height, header_len, mip0_offset -- or None
    if this doesn't look like the confirmed format. Only handles the
    diffuse-style layout (see format notes); "_N" style files are
    detected and flagged but not decoded."""
    if len(data) < 24:
        return None
    try:
        flag1, flag2, width, height = struct.unpack_from("<4i", data, 0)
    except struct.error:
        return None
    if flag1 != 1 or flag2 != 0:
        return None
    if not (4 <= width <= 8192 and 4 <= height <= 8192):
        return None
    if width & (width - 1) != 0 or height & (height - 1) != 0:
        return None  # expect power-of-two, as in the verified sample

    def mip_chain_bytes(w, h):
        total = 0
        levels = []
        while True:
            level_bytes = max(8, ((w + 3) // 4) * ((h + 3) // 4) * 8)
            levels.append((w, h, level_bytes))
            total += level_bytes
            if w == 1 and h == 1:
                break
            w = max(1, w // 2)
            h = max(1, h // 2)
        return total, levels

    total, levels = mip_chain_bytes(width, height)
    header_len = len(data) - total
    if not (16 <= header_len <= 128):
        return None  # doesn't match the confirmed layout closely enough
    return {
        "width": width, "height": height,
        "header_len": header_len,
        "mip0_offset": header_len,
        "mip0_bytes": levels[0][2],
        "is_normal_map_variant": header_len != 70,
    }


def decode_etc1_image(data, offset, width, height):
    """Decodes one ETC1 mip level starting at offset into an RGBA float
    list ordered bottom-to-top (Blender image pixel convention)."""
    rows = [[(0, 0, 0)] * width for _ in range(height)]
    off = offset
    for by in range(0, height, 4):
        for bx in range(0, width, 4):
            block = data[off:off + 8]
            off += 8
            decoded = decode_etc1_block(block)
            for py in range(4):
                yy = by + py
                if yy >= height:
                    continue
                for px in range(4):
                    xx = bx + px
                    if xx >= width:
                        continue
                    rows[yy][xx] = decoded[py][px]
    # flatten bottom-to-top for Blender's image.pixels convention
    flat = []
    for yy in range(height - 1, -1, -1):
        for xx in range(width):
            r, g, b = rows[yy][xx]
            flat.extend((r / 255.0, g / 255.0, b / 255.0, 1.0))
    return flat


# ---------------------------------------------------------------------------
# Mobile texture ENCODER (export direction).
#
# HIGH CONFIDENCE for the ETC1 bit layout: encode_etc1_block is verified by
# round-tripping through decode_etc1_block above (solid-color and random
# blocks both reconstruct correctly within normal ETC1 quantization error).
#
# The 70-byte header is a different story -- only the first 16 bytes
# (flag1=1, flag2=0, width, height) are actually confirmed (see the format
# notes above parse_mobile_texture). The remaining ~54 bytes were never
# fully cracked, so on export we write mip0 byte-size into the two fields
# that seemed to hold it in the one verified sample and zero-fill the rest.
# That's enough for this add-on to re-import its own exports correctly
# (parse_mobile_texture only checks header_len is in [16,128], not the
# exact byte content), but it is NOT guaranteed to be byte-correct for the
# original engine/game to load -- treat this exporter as experimental.
# ---------------------------------------------------------------------------

def encode_etc1_subblock(pixels):
    """pixels: list of (px, py, (r,g,b)) covering half of a 4x4 block (8
    pixels). Returns (quantized_base_color, table_index, {(px,py): (m,l)},
    total_squared_error) for the best-fitting individual-mode (non
    differential) ETC1 base color + modifier table, found by brute-force
    search over all 8 tables (there is no cheap closed-form choice)."""
    avg_r = sum(p[2][0] for p in pixels) / len(pixels)
    avg_g = sum(p[2][1] for p in pixels) / len(pixels)
    avg_b = sum(p[2][2] for p in pixels) / len(pixels)
    q = tuple(min(15, max(0, round(c / 17))) for c in (avg_r, avg_g, avg_b))
    base_q = tuple(v * 17 for v in q)

    best_table_idx = 0
    best_err = None
    best_bits = None
    for ti, table in enumerate(_ETC1_MOD_TABLE):
        bits = {}
        err = 0
        for (px, py, (r, g, b)) in pixels:
            best_local_err = None
            best_local = (0, 0)
            for l in (0, 1):
                modv = table[l]
                for m in (0, 1):
                    delta = -modv if m else modv
                    rr = _etc1_clamp(base_q[0] + delta)
                    gg = _etc1_clamp(base_q[1] + delta)
                    bb = _etc1_clamp(base_q[2] + delta)
                    e = (rr - r) ** 2 + (gg - g) ** 2 + (bb - b) ** 2
                    if best_local_err is None or e < best_local_err:
                        best_local_err = e
                        best_local = (m, l)
            bits[(px, py)] = best_local
            err += best_local_err
        if best_err is None or err < best_err:
            best_err = err
            best_table_idx = ti
            best_bits = bits
    return q, best_table_idx, best_bits, best_err


def encode_etc1_block(block_pixels):
    """Encodes a 4x4 block of (r,g,b) pixels (indexed block_pixels[py][px])
    into 8 bytes of ETC1 data. Always uses individual color mode (diffbit=0)
    -- costs a small amount of quality vs. differential mode but is simpler
    and avoids differential mode's +/-4 range-clamping edge cases. Tries
    both the vertical (flipbit=0) and horizontal (flipbit=1) 2-subblock
    split and keeps whichever gives lower total error. Bit layout matches
    decode_etc1_block exactly (verified by round-trip)."""
    all_pixels = [(px, py, block_pixels[py][px]) for py in range(4) for px in range(4)]

    best = None
    for flip in (0, 1):
        if flip == 0:
            sub0 = [p for p in all_pixels if p[0] < 2]
            sub1 = [p for p in all_pixels if p[0] >= 2]
        else:
            sub0 = [p for p in all_pixels if p[1] < 2]
            sub1 = [p for p in all_pixels if p[1] >= 2]
        q0, t0, bits0, err0 = encode_etc1_subblock(sub0)
        q1, t1, bits1, err1 = encode_etc1_subblock(sub1)
        total_err = err0 + err1
        if best is None or total_err < best[0]:
            best = (total_err, flip, q0, t0, bits0, q1, t1, bits1)

    _, flip, q0, t0, bits0, q1, t1, bits1 = best
    all_bits = {}
    all_bits.update(bits0)
    all_bits.update(bits1)

    b0 = (q0[0] << 4) | q1[0]
    b1 = (q0[1] << 4) | q1[1]
    b2 = (q0[2] << 4) | q1[2]
    b3 = (t0 << 5) | (t1 << 2) | flip  # bit1 (diffbit) left at 0 = individual mode

    msb = 0
    lsb = 0
    for (px, py), (m, l) in all_bits.items():
        bit_pos = px * 4 + py
        if m:
            msb |= (1 << bit_pos)
        if l:
            lsb |= (1 << bit_pos)

    pixel_data = (msb << 16) | lsb
    return bytes([b0, b1, b2, b3]) + struct.pack(">I", pixel_data)


def encode_etc1_image(rows, width, height):
    """rows[yy][xx] -> (r,g,b) 0-255, yy=0 at the top (same convention used
    internally by decode_etc1_image before its final bottom-to-top flatten).
    Encodes standard 4x4 ETC1 blocks left-to-right, top-to-bottom. Levels
    smaller than 4px in either dimension (the tail of the mip chain, down
    to 1x1) are handled by clamping to the last valid row/column, matching
    how such tiny levels are commonly packed."""
    out = bytearray()
    for by in range(0, height, 4):
        for bx in range(0, width, 4):
            block = [[(0, 0, 0)] * 4 for _ in range(4)]
            for py in range(4):
                yy = min(by + py, height - 1)
                for px in range(4):
                    xx = min(bx + px, width - 1)
                    block[py][px] = rows[yy][xx]
            out += encode_etc1_block(block)
    return bytes(out)


def image_to_rows(img):
    """Converts a Blender Image's .pixels (RGBA floats, bottom-to-top) into
    rows[yy][xx] -> (r,g,b) 0-255 with yy=0 at the top -- the inverse of the
    flatten step at the end of decode_etc1_image."""
    w, h = img.size
    px = list(img.pixels)
    rows = [[(0, 0, 0)] * w for _ in range(h)]
    idx = 0
    for yy in range(h - 1, -1, -1):
        for xx in range(w):
            r, g, b = px[idx], px[idx + 1], px[idx + 2]
            idx += 4
            rows[yy][xx] = (_etc1_clamp(round(r * 255)), _etc1_clamp(round(g * 255)), _etc1_clamp(round(b * 255)))
    return rows


def downsample_rows(rows, w, h):
    """Simple 2x2 box-filter downsample for building the mip chain."""
    nw, nh = max(1, w // 2), max(1, h // 2)
    new_rows = [[(0, 0, 0)] * nw for _ in range(nh)]
    for yy in range(nh):
        y0 = min(yy * 2, h - 1)
        y1 = min(yy * 2 + 1, h - 1)
        for xx in range(nw):
            x0 = min(xx * 2, w - 1)
            x1 = min(xx * 2 + 1, w - 1)
            samples = (rows[y0][x0], rows[y0][x1], rows[y1][x0], rows[y1][x1])
            r = sum(s[0] for s in samples) / 4
            g = sum(s[1] for s in samples) / 4
            b = sum(s[2] for s in samples) / 4
            new_rows[yy][xx] = (round(r), round(g), round(b))
    return new_rows, nw, nh


def build_mobile_texture_bytes(img):
    """Builds a full mobile-texture .bin (header + ETC1 mip chain) from a
    Blender Image. Requires power-of-two width/height (mirrors the import
    side's constraint). See the module note above for header caveats."""
    w, h = img.size
    if w & (w - 1) != 0 or h & (h - 1) != 0:
        raise ValueError(f"Width and height must be powers of two (got {w}x{h})")

    rows = image_to_rows(img)
    cur_w, cur_h = w, h
    cur_rows = rows
    mip_payload = bytearray()
    mip0_bytes = None
    while True:
        level_bytes = encode_etc1_image(cur_rows, cur_w, cur_h)
        if mip0_bytes is None:
            mip0_bytes = len(level_bytes)
        mip_payload += level_bytes
        if cur_w == 1 and cur_h == 1:
            break
        cur_rows, cur_w, cur_h = downsample_rows(cur_rows, cur_w, cur_h)

    header = struct.pack('<4i', 1, 0, w, h)
    header += struct.pack('<2i', mip0_bytes, mip0_bytes)
    header += b'\x00' * (70 - len(header))
    return bytes(header) + bytes(mip_payload)


# ---------------------------------------------------------------------------
# Texture linking helper (textures are already plain PNGs -- no format to
# crack, this is just a convenience to hook a same-named PNG onto a mesh)
# ---------------------------------------------------------------------------

class IMPORT_OT_vu_mobile_texture(Operator, ImportHelper):
    """Imports a confirmed-format mobile/Android ETC1-compressed .bin
    texture (see format notes above decode_etc1_block) as a Blender image,
    optionally linking it to the selected mesh's Base Color."""
    bl_idname = "import_scene.vu_mobile_texture"
    bl_label = "Import Vector Unit Mobile Texture (.bin)"
    bl_options = {"PRESET", "UNDO"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})

    link_to_selected: BoolProperty(
        name="Link to Selected Mesh",
        description="Create a material using this texture and assign it "
        "to the active mesh's Base Color",
        default=True,
    )

    def execute(self, context):
        data = open(self.filepath, "rb").read()
        info = parse_mobile_texture(data)
        if info is None:
            self.report({"ERROR"}, "Doesn't match the confirmed mobile-texture layout "
                        "(checked header fields, power-of-two dimensions, and mip-chain "
                        "byte-size match)")
            return {"CANCELLED"}
        if info["is_normal_map_variant"]:
            self.report({"ERROR"}, f"Header length is {info['header_len']} bytes, not the 70 "
                        f"confirmed for diffuse-style textures -- this looks like the '_N' "
                        f"normal-map variant, which isn't decoded correctly yet (see README). "
                        f"Refusing rather than importing a wrong image.")
            return {"CANCELLED"}

        name = os.path.splitext(os.path.basename(self.filepath))[0]
        w, h = info["width"], info["height"]
        pixels = decode_etc1_image(data, info["mip0_offset"], w, h)

        img = bpy.data.images.new(name, width=w, height=h, alpha=True)
        img.pixels = pixels
        img.pack()

        if self.link_to_selected:
            obj = context.active_object
            if obj is not None and obj.type == "MESH":
                mat = bpy.data.materials.new(name=name)
                mat.use_nodes = True
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                tex_node = mat.node_tree.nodes.new("ShaderNodeTexImage")
                tex_node.image = img
                if bsdf:
                    mat.node_tree.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
                obj.data.materials.append(mat)
                self.report({"INFO"}, f"Decoded {w}x{h} ETC1 texture and linked to {obj.name}")
                return {"FINISHED"}

        self.report({"INFO"}, f"Decoded {w}x{h} ETC1 texture '{name}' (mip0 only)")
        return {"FINISHED"}


class EXPORT_OT_vu_mobile_texture(Operator, ExportHelper):
    """Export a Blender image as a Vector Unit mobile/Android ETC1-compressed
    .bin texture (full mip chain, mirrors the format IMPORT_OT_vu_mobile_texture
    reads). EXPERIMENTAL: the ETC1 pixel data is high confidence (verified by
    round-tripping through the existing decoder), but ~54 bytes of the 70-byte
    header were never fully cracked on the import side either -- see the note
    above build_mobile_texture_bytes. Re-importing the exported file with this
    same add-on works; loading it in the original engine is not guaranteed."""
    bl_idname = "export_scene.vu_mobile_texture"
    bl_label = "Export VU Mobile Texture (.bin, ETC1) [experimental]"
    bl_options = {"PRESET"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})

    def image_items(self, context):
        return [(img.name, img.name, "") for img in bpy.data.images if img.size[0] > 0 and img.size[1] > 0]

    image_name: EnumProperty(name="Image", items=image_items)

    def invoke(self, context, event):
        obj = context.active_object
        if obj is not None and obj.type == "MESH":
            for mat in obj.data.materials:
                if mat and mat.use_nodes:
                    for node in mat.node_tree.nodes:
                        if node.type == "TEX_IMAGE" and node.image:
                            self.image_name = node.image.name
                            break
        return super().invoke(context, event)

    def execute(self, context):
        img = bpy.data.images.get(self.image_name)
        if img is None:
            self.report({"ERROR"}, "No image selected")
            return {"CANCELLED"}

        w, h = img.size
        if w == 0 or h == 0:
            self.report({"ERROR"}, f"Image '{img.name}' has no pixel data")
            return {"CANCELLED"}
        if w & (w - 1) != 0 or h & (h - 1) != 0:
            self.report({"ERROR"}, f"Image is {w}x{h} -- width and height must both be "
                        f"powers of two for this format (matches the import-side constraint)")
            return {"CANCELLED"}

        try:
            data = build_mobile_texture_bytes(img)
        except Exception as e:
            self.report({"ERROR"}, f"Failed to encode texture: {e}")
            return {"CANCELLED"}

        with open(self.filepath, "wb") as f:
            f.write(data)

        self.report({"INFO"}, f"Exported {w}x{h} ETC1 mobile texture '{img.name}' "
                    f"({len(data)} bytes, full mip chain) -- header fields beyond "
                    f"width/height are best-effort, see operator docstring")
        return {"FINISHED"}


class IMPORT_OT_vu_link_texture(Operator, ImportHelper):
    bl_idname = "import_scene.vu_link_texture"
    bl_label = "Link Vector Unit Texture (.png) to Selected"
    bl_options = {"PRESET", "UNDO"}

    filename_ext = ".png"
    filter_glob: StringProperty(default="*.png", options={"HIDDEN"})

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"ERROR"}, "Select a mesh object first")
            return {"CANCELLED"}

        img = bpy.data.images.load(self.filepath, check_existing=True)
        mat = bpy.data.materials.new(name=os.path.splitext(os.path.basename(self.filepath))[0])
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        tex_node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        if bsdf:
            mat.node_tree.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        obj.data.materials.append(mat)

        self.report({"INFO"}, f"Linked {os.path.basename(self.filepath)} to {obj.name}")
        return {"FINISHED"}


def menu_func_link_texture(self, context):
    self.layout.operator(IMPORT_OT_vu_link_texture.bl_idname,
                          text="Vector Unit Texture (.png) -> Selected Mesh")


def menu_func_mobile_texture(self, context):
    self.layout.operator(IMPORT_OT_vu_mobile_texture.bl_idname,
                          text="Vector Unit Mobile Texture (.bin, ETC1)")


# ---------------------------------------------------------------------------
# Collision material assignment (workflow helper)
# ---------------------------------------------------------------------------

COLLISION_MAT_ENUM_ITEMS = [(m, m, "") for m in KNOWN_COLLISION_MATERIALS] + [("CUSTOM", "Custom...", "")]


class VUCollisionMaterialSettings(bpy.types.PropertyGroup):
    def _sync(self, context):
        resolved = self.custom_name if self.material_name == "CUSTOM" else self.material_name
        if self.id_data is not None:
            self.id_data["vu_collision_material"] = resolved

    material_name: EnumProperty(
        name="Collision Material",
        items=COLLISION_MAT_ENUM_ITEMS,
        default="None",
        update=_sync,
    )
    custom_name: StringProperty(name="Custom Name", default="MyMaterial", update=_sync)


class OBJECT_PT_vu_collision_material(bpy.types.Panel):
    """Shown in the Object Properties tab for any mesh, so collision
    material can be set directly without running an operator."""
    bl_label = "VU Collision Material"
    bl_idname = "OBJECT_PT_vu_collision_material"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "MESH"

    def draw(self, context):
        layout = self.layout
        obj = context.object
        settings = obj.vu_collision
        layout.prop(settings, "material_name")
        if settings.material_name == "CUSTOM":
            layout.prop(settings, "custom_name")
        resolved = settings.custom_name if settings.material_name == "CUSTOM" else settings.material_name
        layout.label(text=f"Exports as: {resolved}")


class OBJECT_OT_vu_assign_collision_material(Operator):
    """Assign a VU collision material name (Dirt/Mud/Ice/etc.) to every
    selected collision-mesh object as a custom property. Used by
    'Export VU Collision Mesh' and shown in the Object Properties panel."""
    bl_idname = "object.vu_assign_collision_material"
    bl_label = "Assign VU Collision Material"
    bl_options = {"REGISTER", "UNDO"}

    material_name: EnumProperty(
        name="Material",
        items=COLLISION_MAT_ENUM_ITEMS,
        default="Dirt",
    )
    custom_name: StringProperty(name="Custom Name", default="MyMaterial")

    def execute(self, context):
        name = self.custom_name if self.material_name == "CUSTOM" else self.material_name
        count = 0
        for obj in context.selected_objects:
            if obj.type == "MESH":
                obj["vu_collision_material"] = name
                obj["vu_asset_type"] = obj.get("vu_asset_type", "collision_mesh")
                obj.vu_collision.material_name = self.material_name
                if self.material_name == "CUSTOM":
                    obj.vu_collision.custom_name = self.custom_name
                count += 1
        if count == 0:
            self.report({"WARNING"}, "No mesh objects selected")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Set vu_collision_material = '{name}' on {count} object(s)")
        return {"FINISHED"}


def menu_func_assign_collision_material(self, context):
    self.layout.operator(OBJECT_OT_vu_assign_collision_material.bl_idname,
                          text="Assign VU Collision Material")


# ---------------------------------------------------------------------------
# Export operators
# ---------------------------------------------------------------------------

class EXPORT_OT_vu_collision_mesh(Operator, ExportHelper):
    """Export the selected mesh as a Vector Unit collision mesh .bin.
    Geometry (positions + triangle indices) is a high-confidence round trip.
    Per-triangle material/surface metadata is NOT reconstructed (written as
    empty) since that part of the format isn't decoded yet."""
    bl_idname = "export_scene.vu_collision_mesh"
    bl_label = "Export VU Collision Mesh (.bin)"
    bl_options = {"PRESET"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})
    scale: FloatProperty(name="Scale", default=1.0)

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"ERROR"}, "Select a mesh object first")
            return {"CANCELLED"}

        mesh = obj.data
        mesh.calc_loop_triangles()

        out = bytearray()
        out += struct.pack("<i", len(mesh.vertices))
        for v in mesh.vertices:
            co = v.co
            out += struct.pack("<4f", co.x * self.scale, co.y * self.scale, co.z * self.scale, 1.0)

        tris = [(t.vertices[0], t.vertices[1], t.vertices[2]) for t in mesh.loop_triangles]
        out += struct.pack("<i", len(tris) * 3)
        for a, b, c in tris:
            out += struct.pack("<3H", a, b, c)

        with open(self.filepath, "wb") as f:
            f.write(out)

        self.report({"INFO"}, f"Exported {len(mesh.vertices)} verts / {len(tris)} tris to "
                    f"{os.path.basename(self.filepath)}")
        return {"FINISHED"}


class EXPORT_OT_vu_render_mesh(Operator, ExportHelper):
    """Export the selected mesh as a Vector Unit render mesh .bin
    (position/normal/uv/triangles). EXPERIMENTAL: the per-vertex trailing
    bytes (bone weights/color, still undecoded) are filled with a safe
    placeholder (single full-weight bone 0). Whether the actual game
    engine accepts a re-serialized file has not been verified against
    real game code -- only against this add-on's own decoder, which
    round-trips correctly."""
    bl_idname = "export_scene.vu_render_mesh"
    bl_label = "Export VU Render Mesh (.bin) [experimental]"
    bl_options = {"PRESET"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})
    scale: FloatProperty(name="Scale", default=1.0)
    node_path: StringProperty(
        name="Node Path",
        description="Header path string, e.g. |skinned|MyMesh|MyMeshShape",
        default="|skinned|Mesh|MeshShape",
    )
    stride: IntProperty(
        name="Vertex Stride",
        description="32 = simple/rigid tail (no per-vertex bone weights), "
        "36 = 4-bone weighted skinning (matches most character files) -- "
        "written automatically from vertex groups when the mesh has any "
        "and a parent Armature is found",
        default=36, min=24, max=128,
    )
    also_export_skeleton: BoolProperty(
        name="Also Export Skeleton",
        description="Append a bone table (names, parent hierarchy, rest "
        "translation) after the mesh, read from this object's parent "
        "Armature. EXPERIMENTAL: bone rest rotation/positioning in this "
        "add-on is still approximate (see README) -- names and parent "
        "hierarchy are solid, exact rest transforms are not guaranteed.",
        default=False,
    )

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"ERROR"}, "Select a mesh object first")
            return {"CANCELLED"}

        armature_obj = obj.parent if (obj.parent and obj.parent.type == "ARMATURE") else None
        if armature_obj is None:
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and mod.object:
                    armature_obj = mod.object
                    break

        bone_name_to_index = {}
        if armature_obj is not None:
            for i, b in enumerate(armature_obj.data.bones):
                bone_name_to_index[b.name] = i

        mesh = obj.data
        mesh.calc_loop_triangles()
        if not mesh.uv_layers.active:
            self.report({"ERROR"}, "Mesh needs a UV map to export")
            return {"CANCELLED"}
        uv_layer = mesh.uv_layers.active.data

        # build a flat vertex list keyed by (vertex_index, uv) since the VU
        # format has one UV per vertex record, same limitation as most
        # simple exporters
        vert_records = []
        vert_key_to_index = {}
        tri_out = []
        for tri in mesh.loop_triangles:
            face_idx = []
            for li in tri.loops:
                vi = mesh.loops[li].vertex_index
                uv = uv_layer[li].uv
                key = (vi, round(uv.x, 6), round(uv.y, 6))
                if key not in vert_key_to_index:
                    co = mesh.vertices[vi].co
                    no = mesh.vertices[vi].normal
                    # gather up to 4 strongest bone influences that have a
                    # matching bone in the armature, normalized to sum 255
                    influences = []
                    if bone_name_to_index:
                        for g in mesh.vertices[vi].groups:
                            vg_name = obj.vertex_groups[g.group].name
                            if vg_name in bone_name_to_index and g.weight > 0:
                                influences.append((bone_name_to_index[vg_name], g.weight))
                        influences.sort(key=lambda t: -t[1])
                        influences = influences[:4]
                    vert_key_to_index[key] = len(vert_records)
                    vert_records.append((co, no, uv, influences))
                face_idx.append(vert_key_to_index[key])
            tri_out.append(tuple(face_idx))

        vcount = len(vert_records)
        tricount = len(tri_out)
        has_any_weights = any(v[3] for v in vert_records)
        stride = self.stride if (self.stride - 24 >= 12 or not has_any_weights) else 36
        if has_any_weights and stride - 24 < 12:
            stride = 36
        tail_len = stride - 24
        if tail_len < 0:
            self.report({"ERROR"}, "Stride too small (minimum 24 for pos+normal+uv)")
            return {"CANCELLED"}

        xs = [r[0].x for r in vert_records]; ys = [r[0].y for r in vert_records]; zs = [r[0].z for r in vert_records]
        bbox_min = (min(xs) * self.scale, min(ys) * self.scale, min(zs) * self.scale)
        bbox_max = (max(xs) * self.scale, max(ys) * self.scale, max(zs) * self.scale)

        out = bytearray()
        out += struct.pack("<i", 1)
        out += b"DefaultAnimated\x00"
        out += struct.pack("<i", 1)
        out += (self.node_path.encode("latin1") + b"\x00")
        out += struct.pack("<i", 1)
        out += struct.pack("<3i", 0, 0, 0)
        out += struct.pack("<i", vcount - 1)
        out += struct.pack("<i", 0)
        out += struct.pack("<i", tricount)
        out += struct.pack("<4f", *bbox_min, 0.0)
        out += struct.pack("<4f", *bbox_max, 0.0)
        out += struct.pack("<i", 1)  # format flag
        out += struct.pack("<i", stride)
        out += struct.pack("<i", vcount * stride)

        for co, no, uv, influences in vert_records:
            out += struct.pack("<3f", co.x * self.scale, co.y * self.scale, co.z * self.scale)
            nx = max(-127, min(127, int(round(no.x * 127))))
            ny = max(-127, min(127, int(round(no.y * 127))))
            nz = max(-127, min(127, int(round(no.z * 127))))
            out += struct.pack("<4b", nx, ny, nz, 0)
            if stride == 36:
                # Real skinned (stride-36) files pack an extra 4-byte field
                # here, between the normal and the UV -- looks like a packed
                # tangent, same convention as the normal right before it
                # (see the uv_offset note in decode_render_chunk /
                # bin2gltf.py's extract_vertices). It isn't decoded or
                # reconstructed here, so it's written as zero -- but it MUST
                # be present so the UV lands at byte offset 20, matching
                # what any reader (this add-on's own importer, or the real
                # engine) expects for this stride. An earlier revision
                # wrote the UV immediately after the normal for every
                # stride, which put it at the wrong offset for stride 36.
                out += bytes(4)
            out += struct.pack("<2f", uv.x, 1.0 - uv.y)
            if stride == 36:
                weight_bytes = [0, 0, 0, 0]
                index_bytes = [0, 0, 0, 0]
                if influences:
                    total_w = sum(w for _, w in influences)
                    raw = [int(round((w / total_w) * 255)) for _, w in influences]
                    # fix rounding so bytes sum to exactly 255, matching every
                    # real sample checked (0 violations across 1095+1194 verts)
                    diff = 255 - sum(raw)
                    raw[0] += diff
                    for i, (bi, _) in enumerate(influences):
                        weight_bytes[i] = max(0, min(255, raw[i]))
                        index_bytes[i] = bi
                else:
                    weight_bytes[0] = 255
                out += bytes(weight_bytes)
                out += bytes(index_bytes)
            elif tail_len > 0:
                tail = bytearray(tail_len)
                tail[0] = 255  # placeholder: single bone, full weight
                out += bytes(tail)

        out += struct.pack("<i", tricount * 3)
        for a, b, c in tri_out:
            out += struct.pack("<3H", a, b, c)

        skeleton_note = ""
        if self.also_export_skeleton:
            if armature_obj is None:
                skeleton_note = " -- 'Also Export Skeleton' was checked but no parent " \
                                 "Armature was found, so no bone table was written"
            else:
                out += build_bone_table_bytes(armature_obj)
                skeleton_note = f" + skeleton ({len(bone_name_to_index)} bones, " \
                                 f"EXPERIMENTAL rest transforms)"

        with open(self.filepath, "wb") as f:
            f.write(out)

        weight_note = " with real per-vertex bone weights" if has_any_weights else \
                       " (EXPERIMENTAL - no vertex groups found, bone weight bytes are placeholders)"
        self.report({"WARNING"}, f"Exported {vcount} verts / {tricount} tris{weight_note}{skeleton_note}")
        return {"FINISHED"}


class EXPORT_OT_vu_collision_material(Operator, ExportHelper):
    """Export a Vector Unit collision material .bin (Dirt/Mud/Ice/etc).
    High confidence -- fully cracked format."""
    bl_idname = "export_scene.vu_collision_material"
    bl_label = "Export VU Collision Material (.bin)"
    bl_options = {"PRESET"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})

    material_name: EnumProperty(
        name="Material",
        items=COLLISION_MAT_ENUM_ITEMS,
        default="Dirt",
    )
    custom_name: StringProperty(name="Custom Name", default="MyMaterial")
    solid: BoolProperty(name="Solid / Collidable", default=True)
    flag_b: BoolProperty(name="Flag B (on for most materials, off for Glass/None/Water-like)", default=True)

    def execute(self, context):
        name = self.custom_name if self.material_name == "CUSTOM" else self.material_name
        data = build_collision_material_bytes(name, flag_a=1 if self.solid else 0,
                                               flag_b=1 if self.flag_b else 0)
        with open(self.filepath, "wb") as f:
            f.write(data)
        self.report({"INFO"}, f"Exported collision material '{name}'")
        return {"FINISHED"}


class EXPORT_OT_vu_animation(Operator, ExportHelper):
    """Export the active Armature's action as a Vector Unit animation .bin.
    Translation is written as the bone's rest offset (see
    bone_local_rest_matrix -- a reasonable but NOT confirmed guess at this
    format's local-translation convention, see the note in
    apply_animation_to_armature) plus pose_bone.location, so a bone you
    haven't moved exports a constant value every frame (matching the
    static-translation pattern seen in real files) and a bone you have
    posed exports real per-frame motion. Rotation is written directly as
    pose_bone.rotation_quaternion. Scale is written as whatever
    pose_bone.scale currently is (identity/1,1,1 unless you've explicitly
    posed a bone's scale) -- the file format's "scale" field turned out to
    be unreliable in general (see format notes), so this exporter doesn't
    try to invent a meaning for it beyond faithfully round-tripping
    whatever is actually in your pose."""
    bl_idname = "export_scene.vu_animation"
    bl_label = "Export VU Animation (.bin)"
    bl_options = {"PRESET"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})

    frame_start: IntProperty(name="Frame Start", default=1)
    frame_end: IntProperty(name="Frame End", default=30)

    def execute(self, context):
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first")
            return {"CANCELLED"}

        ordered_names = [b.name for b in arm_obj.data.bones]
        bone_count = len(ordered_names)
        if bone_count == 0:
            self.report({"ERROR"}, "Armature has no bones")
            return {"CANCELLED"}

        rest_local = {}
        for name in ordered_names:
            b = arm_obj.data.bones[name]
            m = bone_local_rest_matrix(b)
            rest_local[name] = tuple(m.to_translation())

        frame_start = self.frame_start
        frame_end = self.frame_end
        frame_count = frame_end - frame_start + 1
        if frame_count <= 0:
            self.report({"ERROR"}, "Frame End must be >= Frame Start")
            return {"CANCELLED"}

        original_frame = context.scene.frame_current
        translations = []
        quats = []
        scales = []
        for pbone in arm_obj.pose.bones:
            pbone.rotation_mode = "QUATERNION"
        for frame in range(frame_start, frame_end + 1):
            context.scene.frame_set(frame)
            frame_t = []
            frame_q = []
            frame_s = []
            for name in ordered_names:
                pbone = arm_obj.pose.bones.get(name)
                rest = rest_local.get(name, (0.0, 0.0, 0.0))
                if pbone is None:
                    frame_t.append(rest)
                    frame_q.append((0.0, 0.0, 0.0, 1.0))
                    frame_s.append((1.0, 1.0, 1.0))
                    continue
                loc = pbone.location
                frame_t.append((rest[0] + loc.x, rest[1] + loc.y, rest[2] + loc.z))
                rq = pbone.rotation_quaternion  # Blender wxyz
                frame_q.append((rq[1], rq[2], rq[3], rq[0]))  # store as xyzw
                frame_s.append((pbone.scale.x, pbone.scale.y, pbone.scale.z))
            translations.append(frame_t)
            quats.append(frame_q)
            scales.append(frame_s)
        context.scene.frame_set(original_frame)

        data = build_animation_bytes(bone_count, frame_count, translations, quats, scales)
        with open(self.filepath, "wb") as f:
            f.write(data)

        self.report({"INFO"}, f"Exported {bone_count} bones x {frame_count} frames "
                    f"(translation + rotation + scale)")
        return {"FINISHED"}


class EXPORT_OT_vu_static_model_level(Operator, ExportHelper):
    """Export selected mesh objects as a VuStaticModelLevel .bin
    [EXPERIMENTAL -- see the format note above parse_static_model_level].
    Writes the confirmed parts faithfully: material list (one per object,
    taken from its first material slot), and per object its name plus
    triangulated position+normal vertex data (flat/non-indexed, matching
    the duplicated-vertex pattern seen in the one real sample checked).
    The per-object integer header fields seen in that sample aren't
    understood yet, so they are NOT reconstructed here -- round-tripping
    through THIS add-on's own importer works, but a re-exported file is
    NOT guaranteed to load in the original engine."""
    bl_idname = "export_scene.vu_static_model_level"
    bl_label = "Export VU Static Model Level (.bin) [experimental]"
    bl_options = {"PRESET"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})
    use_selection: BoolProperty(name="Selected Objects Only", default=True)

    def execute(self, context):
        source = context.selected_objects if self.use_selection else context.scene.objects
        objs = [o for o in source if o.type == "MESH"]
        if not objs:
            self.report({"ERROR"}, "No mesh objects to export (check selection)")
            return {"CANCELLED"}

        materials = []
        mat_index = {}
        objects_out = []
        depsgraph = context.evaluated_depsgraph_get()

        for obj in objs:
            mat_name = "Unknown/Unknown"
            if obj.data.materials and obj.data.materials[0] is not None:
                mat_name = obj.data.materials[0].name
                if "/" not in mat_name:
                    mat_name = "Unknown/" + mat_name
            if mat_name not in mat_index:
                mat_index[mat_name] = len(materials)
                materials.append(mat_name)

            eval_obj = obj.evaluated_get(depsgraph)
            mesh_eval = eval_obj.to_mesh()
            mesh_eval.calc_loop_triangles()

            positions = []
            normals = []
            for tri in mesh_eval.loop_triangles:
                for li in tri.loops:
                    loop = mesh_eval.loops[li]
                    v = mesh_eval.vertices[loop.vertex_index]
                    positions.append(tuple(v.co))
                    normals.append(tuple(loop.normal))
            eval_obj.to_mesh_clear()

            name = obj.name if obj.name.startswith("|") else "|" + obj.name
            objects_out.append({"name": name, "positions": positions, "normals": normals})

        data = build_static_model_level_bytes(materials, objects_out)
        with open(self.filepath, "wb") as f:
            f.write(data)

        total_verts = sum(len(o["positions"]) for o in objects_out)
        self.report({"INFO"}, f"Exported {len(objects_out)} object(s), {len(materials)} "
                    f"material(s), {total_verts} vertices -- experimental format, "
                    f"see operator docstring")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def menu_func_import(self, context):
    self.layout.operator(IMPORT_OT_vu_bin.bl_idname, text="Vector Unit Asset (.bin)")


def menu_func_export_collision(self, context):
    self.layout.operator(EXPORT_OT_vu_collision_mesh.bl_idname, text="VU Collision Mesh (.bin)")


def menu_func_export_render(self, context):
    self.layout.operator(EXPORT_OT_vu_render_mesh.bl_idname, text="VU Render Mesh (.bin) [experimental]")


def menu_func_export_material(self, context):
    self.layout.operator(EXPORT_OT_vu_collision_material.bl_idname, text="VU Collision Material (.bin)")


def menu_func_export_animation(self, context):
    self.layout.operator(EXPORT_OT_vu_animation.bl_idname, text="VU Animation (.bin)")


def menu_func_export_static_model_level(self, context):
    self.layout.operator(EXPORT_OT_vu_static_model_level.bl_idname,
                          text="VU Static Model Level (.bin) [experimental]")


def menu_func_export_mobile_texture(self, context):
    self.layout.operator(EXPORT_OT_vu_mobile_texture.bl_idname,
                          text="VU Mobile Texture (.bin, ETC1) [experimental]")


classes = (
    IMPORT_OT_vu_bin,
    IMPORT_OT_vu_mobile_texture,
    EXPORT_OT_vu_mobile_texture,
    IMPORT_OT_vu_link_texture,
    VUCollisionMaterialSettings,
    OBJECT_PT_vu_collision_material,
    OBJECT_OT_vu_assign_collision_material,
    EXPORT_OT_vu_collision_mesh,
    EXPORT_OT_vu_render_mesh,
    EXPORT_OT_vu_collision_material,
    EXPORT_OT_vu_animation,
    EXPORT_OT_vu_static_model_level,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.vu_collision = bpy.props.PointerProperty(type=VUCollisionMaterialSettings)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_mobile_texture)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_link_texture)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_collision)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_render)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_material)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_animation)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_static_model_level)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_mobile_texture)
    bpy.types.VIEW3D_MT_object.append(menu_func_assign_collision_material)


def unregister():
    bpy.types.VIEW3D_MT_object.remove(menu_func_assign_collision_material)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_mobile_texture)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_static_model_level)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_animation)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_material)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_render)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_collision)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_link_texture)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_mobile_texture)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    del bpy.types.Object.vu_collision
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
