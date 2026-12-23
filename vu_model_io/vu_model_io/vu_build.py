"""
Pure-Python glue between Blender-style per-corner mesh data and the VU container.
No bpy import -> unit-testable outside Blender.
"""
import math
import struct

try:
    from . import vu_format as F
except ImportError:                      # running as plain script / tests
    import vu_format as F

# ------------------------------------------------------------------ helpers
def enc_normal(n):
    l = math.sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]) or 1.0
    return tuple(max(-127, min(127, int(round(n[k] / l * 127.0)))) for k in range(3)) + (0,)

def dec_normal(b):
    v = [b[0] / 127.0, b[1] / 127.0, b[2] / 127.0]
    l = math.sqrt(sum(a * a for a in v)) or 1.0
    return tuple(a / l for a in v)

def pack_s8x4(b):
    return int.from_bytes(bytes(x & 255 for x in b), 'little', signed=True)

def unpack_s8x4(i):
    raw = int(i).to_bytes(4, 'little', signed=True)
    return tuple(x - 256 if x > 127 else x for x in raw)

def enc_color(c):
    return tuple(max(0, min(255, int(round(x * 255.0)))) for x in c)

def normalize_weights(pairs):
    """pairs [(bone_index, weight)] -> (idx4, wgt4); weights sum to exactly 255.
    Keeps the 4 strongest influences and orders them by bone index (as the engine's own data does)."""
    pairs = [(b, w) for b, w in pairs if w > 1e-6]
    pairs.sort(key=lambda p: -p[1])
    pairs = pairs[:4]
    if not pairs:
        return (0, 0, 0, 0), (255, 0, 0, 0)
    tot = sum(w for _, w in pairs)
    ws = [int(round(w / tot * 255.0)) for _, w in pairs]
    ws[0] += 255 - sum(ws)                      # fix rounding on the strongest influence
    ent = sorted(zip([b for b, _ in pairs], ws))
    ent = [e for e in ent if e[1] > 0] or [(pairs[0][0], 255)]
    while len(ent) < 4:
        ent.append((0, 0))
    return tuple(b for b, _ in ent), tuple(w for _, w in ent)

def bbox8(pts):
    if not pts:
        return (0.0,) * 8
    mn = [min(p[k] for p in pts) for k in range(3)]
    mx = [max(p[k] for p in pts) for k in range(3)]
    return (mn[0], mn[1], mn[2], 0.0, mx[0], mx[1], mx[2], 0.0)

def compute_tangents(pos, nor, uv, tris, nverts):
    """Per-vertex tangents from triangle UVs (Lengyel). Returns list of 3-tuples."""
    acc = [[0.0, 0.0, 0.0] for _ in range(nverts)]
    for a, b, c in tris:
        p0, p1, p2 = pos[a], pos[b], pos[c]
        u0, u1, u2 = uv[a], uv[b], uv[c]
        e1 = [p1[k] - p0[k] for k in range(3)]; e2 = [p2[k] - p0[k] for k in range(3)]
        du1, dv1 = u1[0] - u0[0], u1[1] - u0[1]; du2, dv2 = u2[0] - u0[0], u2[1] - u0[1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) < 1e-12:
            continue
        r = 1.0 / det
        t = [(e1[k] * dv2 - e2[k] * dv1) * r for k in range(3)]
        for v in (a, b, c):
            for k in range(3):
                acc[v][k] += t[k]
    out = []
    for i in range(nverts):
        n = nor[i]; t = acc[i]
        d = sum(n[k] * t[k] for k in range(3))
        t = [t[k] - n[k] * d for k in range(3)]
        l = math.sqrt(sum(a * a for a in t))
        if l < 1e-9:                          # fallback: any perpendicular
            ax = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
            t = [ax[1]*n[2]-ax[2]*n[1], ax[2]*n[0]-ax[0]*n[2], ax[0]*n[1]-ax[1]*n[0]]
            l = math.sqrt(sum(a * a for a in t)) or 1.0
        out.append(tuple(a / l for a in t))
    return out

PLATFORMS = ('mobile', 'pc', 'ps4')          # Android Beach Buggy Racing 1 (reference), PC, PS4 (BBR1)


def platform_of(layouts):
    """Which platform's vertex format a set of layouts belongs to."""
    if any(c in F.WIDE_CODES for l in layouts for c in l):
        return 'pc'
    if any('u' in l for l in layouts):
        return 'ps4'
    return 'mobile'


def convert_layout(layout, platform):
    """Re-express a vertex layout for another platform.
       mobile : 8-bit normal/tangent, float UV (the Android BBR1 layout, 36 bytes skinned)
       pc     : 16-bit snorm normal/tangent, float UV (44 bytes skinned)
       ps4    : 8-bit normal/tangent, half-float UV (32 bytes skinned)"""
    mob = layout.translate(str.maketrans({'n': 'N', 'h': 'N', 'F': 'N', 't': 'T', 'j': 'T', 'G': 'T', 'X': None, 'u': 'U'}))
    if platform == 'pc':
        return mob.translate(str.maketrans('NT', 'nt'))
    if platform == 'ps4':
        return mob.replace('U', 'u')
    return mob


def pick_layout(skinned, tangents, colors, platform='mobile'):
    if skinned:
        lay = 'PNTUWI' if tangents else ('PNUWIC' if colors else 'PNUWI')
    elif tangents and colors:
        lay = 'PNTUC'
    elif tangents:
        lay = 'PNTU'
    elif colors:
        lay = 'PNUC'
    else:
        lay = 'PNU'
    return convert_layout(lay, platform) if platform != 'mobile' else lay


def _unit(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l) if l > 0 else (0.0, 0.0, 0.0)

# ------------------------------------------------------------------ import side
def extract_mesh(model, mi):
    """
    Returns plain data for mesh #mi, vertices shared across chunks of the same group:
      verts[i] = dict(pos, nor, uv, col, tan, wi, ww)  (fields absent if layout lacks them)
      faces [(a,b,c)], face_chunk [chunk index], chunk_info [(group, material name)]
    """
    me = model.meshes[mi]
    remap = {}
    verts = []
    faces = []; face_chunk = []; chunk_info = []
    for ci, ch in enumerate(me.chunks):
        g = model.groups[ch.group]
        mat = model.materials[ch.material] if ch.material < len(model.materials) else 'Material'
        chunk_info.append((ch.group, mat, g.layout))
        ids = g.indices[ch.istart:ch.istart + 3 * ch.ntri]
        for t in range(0, len(ids) - 2, 3):
            tri = []
            for vi in ids[t:t + 3]:
                key = (ch.group, vi)
                if key not in remap:
                    d = {'pos': g.pos[vi]}
                    L = g.layout
                    nc, tc = F.normal_code(L), F.tangent_code(L)
                    if nc: d['nor'] = dec_normal(g.nor[vi]) if nc == 'N' else _unit(F.decode_vec(nc, g.nor[vi]))
                    if F.uv_code(L): d['uv'] = tuple(g.uv[vi])
                    if 'C' in L: d['col'] = tuple(x / 255.0 for x in g.col[vi])
                    if tc:
                        # Blender keeps tangents as packed 8-bit ints; PC's wider tangents are re-expanded on export
                        d['tan'] = pack_s8x4(g.tan[vi]) if tc == 'T' else pack_s8x4(F.encode_vec('T', _unit(F.decode_vec(tc, g.tan[vi]))))
                    if 'X' in L: d['xtra'] = struct.unpack('<2i', g.xtra[vi])
                    if 'W' in L:
                        d['wi'] = g.idx[vi]; d['ww'] = g.wgt[vi]
                    remap[key] = len(verts); verts.append(d)
                tri.append(remap[key])
            faces.append(tuple(tri)); face_chunk.append(ci)
    return {'name': me.name, 'verts': verts, 'faces': faces, 'face_chunk': face_chunk, 'chunk_info': chunk_info}

# ------------------------------------------------------------------ export side
def assemble(materials, meshes, group_layouts, bones=None, nodes=None, skel_bbox=None):
    """
    materials : list[str] (model material table; may be extended in place by caller beforehand)
    meshes    : list of dict {name, chunks:[{group, material(int), tris:[(c,c,c)]}]}
                c = dict(pos, nor, uv, [col(4 floats)], [tan(3 floats or packed int)],
                         [wi(4 ints), ww(4 ints)])
    group_layouts : list[str] layout per group id
    """
    m = F.Model()
    m.materials = list(materials)
    m.groups = [F.Group(l) for l in group_layouts]
    for mesh in meshes:
        me = F.Mesh(mesh['name'])
        allpts = []
        for ch in mesh['chunks']:
            g = m.groups[ch['group']]
            L = g.layout
            vmin = g.nverts; istart = len(g.indices)
            cache = {}
            used_pts = {}
            for tri in ch['tris']:
                for c in tri:
                    key = (tuple(c['pos']), tuple(c['nor']) if 'nor' in c else None,
                           tuple(c['uv']), tuple(c.get('col', ())), tuple(c['tan']) if isinstance(c.get('tan'), (tuple, list)) else c.get('tan'),
                           tuple(c.get('wi', ())), tuple(c.get('ww', ())), tuple(c.get('xtra', ())))
                    vi = cache.get(key)
                    if vi is None:
                        vi = g.nverts
                        g.pos.append(tuple(c['pos']))
                        nc, tc = F.normal_code(L), F.tangent_code(L)
                        if nc: g.nor.append(enc_normal(c['nor']) if nc == 'N' else F.encode_vec(nc, _unit(c['nor'])))
                        if tc:
                            t = c['tan']
                            if tc == 'T':
                                g.tan.append(unpack_s8x4(t) if isinstance(t, int) else enc_normal(t))
                            else:
                                v = F.decode_vec('T', unpack_s8x4(t)) if isinstance(t, int) else _unit(t)
                                g.tan.append(F.encode_vec(tc, v))
                        if 'X' in L: g.xtra.append(struct.pack('<2i', *c['xtra']) if 'xtra' in c else bytes(8))
                        if F.uv_code(L): g.uv.append(tuple(c['uv']))
                        if 'C' in L: g.col.append(enc_color(c['col']) if 'col' in c else (255, 255, 255, 255))
                        if 'W' in L:
                            g.idx.append(tuple(c['wi'])); g.wgt.append(tuple(c['ww']))
                        cache[key] = vi
                    if vi > 65535:
                        raise ValueError("group %d exceeds 65536 vertices (16-bit indices); split the mesh" % ch['group'])
                    g.indices.append(vi)
                    used_pts[vi] = c['pos']
            vmax = g.nverts - 1 if g.nverts > vmin else vmin
            pts = list(used_pts.values())
            allpts += pts
            me.chunks.append(F.Chunk(ch['group'], ch['material'], vmin, vmax, istart, len(ch['tris']), bbox8(pts)))
        me.bbox = bbox8(allpts)
        m.meshes.append(me)
    if bones is not None:
        m.bones = bones
        m.skel_bbox = skel_bbox or bbox8([b.pos for b in bones])
    else:
        m.nodes = nodes
    return m


# ------------------------------------------------------------------ tangent helpers (per corner, seam-safe)
def packed_tangent_ok(i):
    """A stored packed tangent is usable only if it is a real unit vector (zero = never written)."""
    v = unpack_s8x4(i)
    ln = math.sqrt((v[0] * v[0] + v[1] * v[1] + v[2] * v[2])) / 127.0
    return 0.9 < ln < 1.1


def tri_tangent(p0, p1, p2, uv0, uv1, uv2):
    """Unnormalised tangent (direction of increasing U) of one triangle, or None if its UVs are degenerate."""
    e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    du1, dv1 = uv1[0] - uv0[0], uv1[1] - uv0[1]
    du2, dv2 = uv2[0] - uv0[0], uv2[1] - uv0[1]
    det = du1 * dv2 - du2 * dv1
    if abs(det) < 1e-12:
        return None
    r = 1.0 / det
    return ((e1[0] * dv2 - e2[0] * dv1) * r, (e1[1] * dv2 - e2[1] * dv1) * r, (e1[2] * dv2 - e2[2] * dv1) * r)


def orthonormal_tangent(t, n):
    """Unit tangent perpendicular to normal n (falls back to any perpendicular when t is missing/degenerate)."""
    if t is not None:
        d = n[0] * t[0] + n[1] * t[1] + n[2] * t[2]
        t = (t[0] - n[0] * d, t[1] - n[1] * d, t[2] - n[2] * d)
        l = math.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2])
        if l > 1e-9:
            return (t[0] / l, t[1] / l, t[2] / l)
    ax = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    t = (ax[1] * n[2] - ax[2] * n[1], ax[2] * n[0] - ax[0] * n[2], ax[0] * n[1] - ax[1] * n[0])
    l = math.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) or 1.0
    return (t[0] / l, t[1] / l, t[2] / l)
