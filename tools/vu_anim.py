"""
Vector Unit animation (VuAnimationAsset) reader / writer + the maths to map it onto Blender pose bones.
Pure Python + numpy (Blender ships numpy).

File layout (little endian), validated on 156/156 files (size == 8 + nBones*nFrames*32 + 33):
  u32 nBones ; u32 nFrames
  nFrames x nBones x { f32 pos[3]; i16 quat[4] (X,Y,Z,W / 32767, row-vector convention); f32 scale[3] }   PARENT-RELATIVE local transforms,
                                                                                  bone order = the model's skeleton
  f32[8] bbox (min xyz,0 , max xyz,0)    culling bounds (engine-computed; we write a padded estimate)
  u8 flag                                 0/1 (kept as-is; probably 'loops')
Frames are sampled at a fixed rate (the file stores no frame rate; 30 fps is used for Blender).
"""
import struct
import math
import numpy as np


class Animation:
    def __init__(self, nbones=0):
        self.nbones = nbones
        self.pos = np.zeros((0, nbones, 3), np.float32)
        self.quat = np.zeros((0, nbones, 4), np.int16)      # raw X,Y,Z,W (row-vector / transposed convention)
        self.scale = np.ones((0, nbones, 3), np.float32)
        self.bbox = (0.0,) * 8
        self.flag = 0

    @property
    def nframes(self):
        return self.pos.shape[0]


def read_animation(d):
    nb, nf = struct.unpack_from('<2I', d, 0)
    if len(d) != 8 + nb * nf * 32 + 33:
        raise ValueError("not an animation file")
    a = Animation(nb)
    rec = np.frombuffer(d, dtype=np.uint8, count=nb * nf * 32, offset=8).reshape(nf, nb, 32)
    a.pos = np.ascontiguousarray(rec[:, :, 0:12]).view('<f4').reshape(nf, nb, 3).copy()
    a.quat = np.ascontiguousarray(rec[:, :, 12:20]).view('<i2').reshape(nf, nb, 4).copy()
    a.scale = np.ascontiguousarray(rec[:, :, 20:32]).view('<f4').reshape(nf, nb, 3).copy()
    a.bbox = struct.unpack_from('<8f', d, 8 + nb * nf * 32)
    a.flag = d[-1]
    return a


def write_animation(a):
    nf, nb = a.nframes, a.nbones
    rec = np.zeros((nf, nb, 32), np.uint8)
    rec[:, :, 0:12] = np.ascontiguousarray(a.pos.astype('<f4')).view(np.uint8).reshape(nf, nb, 12)
    rec[:, :, 12:20] = np.ascontiguousarray(a.quat.astype('<i2')).view(np.uint8).reshape(nf, nb, 8)
    rec[:, :, 20:32] = np.ascontiguousarray(a.scale.astype('<f4')).view(np.uint8).reshape(nf, nb, 12)
    return (struct.pack('<2I', nb, nf) + rec.tobytes() + struct.pack('<8f', *a.bbox) + bytes([a.flag & 255]))


# ---------------------------------------------------------------- transform maths
def quat_raw_to_mat3(q):
    """Raw int16 (X,Y,Z,W) -> rotation matrix for column vectors.
    The engine uses a row-vector convention (like its node matrices), so the matrix is the TRANSPOSE of the
    textbook quaternion matrix. Verified: with this reading the bind pose reproduces the animations' exact
    bone offsets (e.g. Spine1 = (0.119, 0, 0)) to 0.1 mm; the textbook reading never does."""
    x, y, z, w = [c / 32767.0 for c in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
                     [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
                     [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]])


def mat3_to_quat(R):
    """Rotation matrix -> unit quaternion (w,x,y,z), w >= 0."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    q = (w / n, x / n, y / n, z / n)
    return q if q[0] >= 0 else tuple(-c for c in q)


def compose(pos, quat_raw, scale):
    M = np.eye(4)
    M[:3, :3] = quat_raw_to_mat3(quat_raw) * np.asarray(scale, dtype=np.float64)
    M[:3, 3] = pos
    return M


def decompose(M):
    """4x4 -> (pos, rotation 3x3, scale3). Scale = column lengths (negative if mirrored)."""
    s = np.linalg.norm(M[:3, :3], axis=0)
    s[s == 0] = 1.0
    R = M[:3, :3] / s
    if np.linalg.det(R) < 0:
        s[0] = -s[0]
        R[:, 0] = -R[:, 0]
    return M[:3, 3].copy(), R, s


def rot_to_raw(R, ref=None):
    """Rotation matrix (column-vector convention) -> raw int16 (X,Y,Z,W), the inverse of quat_raw_to_mat3.
    Picks the hemisphere closest to `ref` (the previous frame's raw value) to avoid sign flips between frames."""
    w, x, y, z = mat3_to_quat(np.asarray(R, dtype=np.float64).T)      # transpose: engine row-vector convention
    q = np.array([x, y, z, w])
    if ref is not None and float(np.dot(q, np.asarray(ref, dtype=np.float64))) < 0:
        q = -q
    return np.clip(np.rint(q * 32767.0), -32767, 32767).astype(np.int16)


def bind_matrices(bones):
    """bones: objects with .pos .quat(raw) .scale .parent (file/engine space) -> (world[], local[])"""
    world, local = [], []
    for i, b in enumerate(bones):
        M = compose(b.pos, b.quat, b.scale)
        world.append(M)
    for i, b in enumerate(bones):
        local.append(np.linalg.inv(world[b.parent]) @ world[i] if b.parent >= 0 else world[i])
    return world, local


def _angle(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))


def track_modes(anim, bones):
    """Per bone (pos_mode, rot_mode), each 'none' | 'abs' | 'add'.
      none : the clip stores an empty record (position exactly 0 / identity rotation) -> keep the bind pose
      abs  : an absolute parent-relative pose (what most clips contain)
      add  : an additive delta on top of the bind pose (e.g. Standing_Breathing: millimetre hip bob, tiny rotations)
    A track is additive when its values sit closer to zero/identity than to the bind pose."""
    _, Le = bind_matrices(bones)
    q = anim.quat.astype(np.float64) / 32767.0
    modes = []
    for b in range(anim.nbones):
        Lp = Le[b][:3, 3]
        Lr = decompose(Le[b])[1]
        pm = 'none'
        if np.abs(anim.pos[:, b]).max() > 1e-7:
            near_zero = np.linalg.norm(anim.pos[:, b], axis=1).mean()
            near_bind = np.linalg.norm(anim.pos[:, b] - Lp, axis=1).mean()
            pm = 'add' if (np.linalg.norm(Lp) > 0.02 and near_zero < near_bind) else 'abs'
        rm = 'none'
        if np.abs(q[:, b, :3]).max() > 2e-3:
            step = max(1, anim.nframes // 24)
            to_id = np.mean([_angle(quat_raw_to_mat3(anim.quat[f, b])) for f in range(0, anim.nframes, step)])
            to_bind = np.mean([_angle(Lr.T @ quat_raw_to_mat3(anim.quat[f, b])) for f in range(0, anim.nframes, step)])
            rm = 'add' if to_id + math.radians(3.0) < to_bind else 'abs'
        modes.append((pm, rm))
    return modes


def effective_locals(anim, bones):
    """frames x bones list of 4x4 absolute parent-relative matrices: absent channels come from the bind pose,
    additive channels are composed onto it, absolute channels are used as stored."""
    _, Le = bind_matrices(bones)
    modes = track_modes(anim, bones)
    bind_rot = [decompose(L)[1] for L in Le]
    out = []
    for f in range(anim.nframes):
        row = []
        for b in range(anim.nbones):
            pm, rm = modes[b]
            Lp, Lr = Le[b][:3, 3], bind_rot[b]
            R = quat_raw_to_mat3(anim.quat[f, b])
            p = np.asarray(anim.pos[f, b], dtype=np.float64)
            A = np.eye(4)
            A[:3, 3] = Lp if pm == 'none' else (Lp + Lr @ p if pm == 'add' else p)
            A[:3, :3] = (Lr if rm == 'none' else (Lr @ R if rm == 'add' else R)) * np.asarray(anim.scale[f, b], dtype=np.float64)
            row.append(A)
        out.append(row)
    return out


def frame_correction(engine_world, blender_rest, conv):
    """Constant rotation C4 relating the engine's bone frame to Blender's (they point along different axes):
         blender_rest[b] = conv @ engine_world[b] @ C4[b]"""
    out = []
    for We, Bb in zip(engine_world, blender_rest):
        C = np.linalg.inv(conv @ We) @ np.asarray(Bb, dtype=np.float64)
        C[:3, 3] = 0.0
        out.append(C)
    return out


# ---------------------------------------------------------------- animation  <->  Blender pose-bone basis matrices
def anim_to_basis(anim, bones, blender_rest, conv):
    """-> list over frames of list over bones of 4x4 pose-bone basis matrices (matrix_basis)."""
    We, Le = bind_matrices(bones)
    C = frame_correction(We, blender_rest, conv)
    Ci = [np.linalg.inv(c) for c in C]
    LeI = [np.linalg.inv(m) for m in Le]
    eff = effective_locals(anim, bones)
    out = []
    for f in range(anim.nframes):
        out.append([Ci[b] @ (LeI[b] @ eff[f][b]) @ C[b] for b in range(anim.nbones)])
    return out


def basis_to_anim(basis_frames, bones, blender_rest, conv, flag=0):
    """Inverse of anim_to_basis. basis_frames[f][b] = 4x4 matrix_basis. Bbox is a padded estimate."""
    nb = len(bones)
    nf = len(basis_frames)
    We, Le = bind_matrices(bones)
    C = frame_correction(We, blender_rest, conv)
    Ci = [np.linalg.inv(c) for c in C]
    a = Animation(nb)
    a.pos = np.zeros((nf, nb, 3), np.float32)
    a.quat = np.zeros((nf, nb, 4), np.int16)
    a.scale = np.ones((nf, nb, 3), np.float32)
    prev = [None] * nb
    for f in range(nf):
        for b in range(nb):
            A = Le[b] @ C[b] @ np.asarray(basis_frames[f][b], dtype=np.float64) @ Ci[b]
            p, R, s = decompose(A)
            q = rot_to_raw(R, None if prev[b] is None else prev[b] / 32767.0)
            prev[b] = q
            a.pos[f, b] = p
            a.quat[f, b] = q
            a.scale[f, b] = s
    a.flag = flag
    a.bbox = estimate_bbox(a, bones)
    return a


def chain_positions(anim, parents):
    """Bone positions in the root's own frame (root transform ignored) for every frame -> (nf, nb, 3)."""
    nf, nb = anim.nframes, anim.nbones
    out = np.zeros((nf, nb, 3))
    for f in range(nf):
        W = [None] * nb
        for b in range(nb):
            L = compose(anim.pos[f, b], anim.quat[f, b], anim.scale[f, b])
            if parents[b] < 0:
                L = np.eye(4)
            W[b] = L if parents[b] < 0 else W[parents[b]] @ L
            out[f, b] = W[b][:3, 3]
    return out


def estimate_bbox(anim, bones, pad=0.25):
    """Padded bounds of the animated bones (the engine's exact value comes from its asset compiler and is
    only used for culling, so a generous box is safe)."""
    if anim.nframes == 0:
        return (0.0,) * 8
    P = chain_positions(anim, [b.parent for b in bones]).reshape(-1, 3)
    mn, mx = P.min(0), P.max(0)
    ext = np.maximum(mx - mn, 1e-3)
    mn = mn - ext * pad
    mx = mx + ext * pad
    return (float(mn[0]), float(mn[1]), float(mn[2]), 0.0, float(mx[0]), float(mx[1]), float(mx[2]), 0.0)


def validate_animation(a):
    """Raise ValueError if the animation could not be loaded safely by the engine."""
    if a.nbones < 1 or a.nframes < 1:
        raise ValueError("animation needs at least one bone and one frame")
    if not (np.isfinite(a.pos).all() and np.isfinite(a.scale).all()):
        raise ValueError("animation contains non-finite values")
    if (np.abs(a.scale) < 1e-6).any():
        raise ValueError("animation contains a zero scale")
    if not np.isfinite(np.array(a.bbox)).all():
        raise ValueError("animation bounds are invalid")
    n = np.abs(a.quat.astype(np.float64) / 32767.0)
    if ((n * n).sum(axis=2) < 1e-6).any():
        raise ValueError("animation contains a zero rotation")
