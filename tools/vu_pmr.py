"""
PMR layout files (the reverse-engineering notes used to describe a model's binary layout) and a checker that compares
one against a real file. A PMR line is:   NAME 0xOFFSET, COUNT, GAP, KIND, TYPE
where GAP is the number of bytes between consecutive elements (so stride = element size + GAP).

  VB   XYZ  Float      vertex positions            VTB  UV Float     texture coordinates
  FB   Triangles Short index buffer                SKB_PARENT / SKB_POS / SKB_ROT / SKB_SCALE  skeleton
"""
import re

ELEMENT_SIZE = {('XYZ', 'Float'): 12, ('UV', 'Float'): 8, ('UV', 'Half_Float'): 4, ('Triangles', 'Short'): 2, ('ID', 'Short'): 2,
                ('XYZ', 'Short'): 6, ('WXYZ', 'Short_Signed'): 8, ('XYZW', 'Short_Signed'): 8}


def parse_pmr(text):
    out = {}
    for line in text.replace('\r', '').split('\n'):
        m = re.match(r'^\s*([A-Z_]+)\s+(0x[0-9A-Fa-f]+|\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([A-Za-z]+)\s*,\s*([A-Za-z_]+)\s*$', line)
        if m:
            name, off, count, gap, kind, typ = m.groups()
            size = ELEMENT_SIZE.get((kind, typ))
            out[name] = {'offset': int(off, 0), 'count': int(count), 'gap': int(gap), 'kind': kind, 'type': typ,
                         'elem': size, 'stride': (size + int(gap)) if size else None}
    return out


def check_pmr(model, pmr):
    """Compare a PMR with a parsed model (vu_format.Model). -> list of (what, pmr value, file value, status)
    status: ok / MISMATCH / note"""
    try:
        from . import vu_format as F
    except ImportError:                       # running as a plain script
        import vu_format as F
    rows = []
    def add(what, a, b, soft=False):
        rows.append((what, a, b, 'ok' if a == b else ('note' if soft else 'MISMATCH')))
    g = model.groups[0]
    stride = F.layout_stride(g.layout)
    if 'VB' in pmr:
        v = pmr['VB']
        add("vertex data offset", hex(v['offset']), hex(g.vb_off))
        add("vertex count", v['count'], g.nverts)
        add("vertex stride (12 + gap)", v['stride'], stride)
    if 'VTB' in pmr:
        u = pmr['VTB']
        uvc = F.uv_code(g.layout)
        uv_off = sum(F.FIELD_SIZE[c] for c in g.layout[:g.layout.index(uvc)])
        add("UV offset inside the vertex", u['offset'] - pmr['VB']['offset'] if 'VB' in pmr else None, uv_off)
        add("UV stride (8 + gap)", u['stride'], stride)
    if 'FB' in pmr:
        add("index data offset", hex(pmr['FB']['offset']), hex(g.ib_off))
        add("index count", pmr['FB']['count'], len(g.indices), soft=True)
    if model.animated:
        nb = len(model.bones)
        par = model.tail_off + 4 + 32 * nb
        pos = par + 4 * nb
        for key, off in (('SKB_PARENT', par), ('SKB_POS', pos), ('SKB_ROT', pos + 12), ('SKB_SCALE', pos + 20)):
            if key in pmr:
                add(key + " offset", hex(pmr[key]['offset']), hex(off))
        if 'SKB_PARENT' in pmr:
            add("bone count", pmr['SKB_PARENT']['count'], nb)
    return rows


def describe_pmr(pmr):
    """Plain-language analysis of one PMR: platform guess, vertex size, container order. Used by `pmr-info`."""
    L = []
    vb, uv, fb = pmr.get('VB'), pmr.get('VTB'), pmr.get('FB')
    sk = pmr.get('SKB_PARENT')
    if not (vb and uv and fb):
        return ["not a model PMR (needs VB, VTB and FB lines)"]
    stride = 12 + vb['gap']
    uv_off = uv['offset'] - vb['offset']
    L.append("vertices: %d x %d bytes (12 position + %d), UV %s at +%d (%d bytes)" % (
        vb['count'], stride, vb['gap'], uv['type'], uv_off, uv['elem'] or 0))
    L.append("index buffer: %d indices (u16) at 0x%X" % (fb['count'], fb['offset']))
    guess = None
    if uv['type'] == 'Half_Float':
        guess = "PS4 (half-float UVs, 32-byte skinned vertex) - supported"
    elif stride == 44:
        guess = "PC (wide normals/tangents, 44-byte skinned vertex) - supported, the exact encoding is detected from the data"
    elif stride == 36 and sk and sk['offset'] < vb['offset']:
        guess = "Beach Buggy Racing 2 (same 36-byte vertex as Android BBR1 but a different container) - NOT supported yet"
    elif stride == 36:
        guess = "Android Beach Buggy Racing 1 (reference platform) - supported"
    L.append("platform guess: " + (guess or "unknown vertex size %d" % stride))
    if sk:
        pos, rot, sc = pmr.get('SKB_POS'), pmr.get('SKB_ROT'), pmr.get('SKB_SCALE')
        L.append("skeleton: %d bones, parents at 0x%X (%s the vertex data)" % (
            sk['count'], sk['offset'], 'BEFORE' if sk['offset'] < vb['offset'] else 'after'))
        if pos and rot and sc:
            L.append("bone record: position 12 + rotation %d + scale 12 bytes; rotation labelled '%s %s'" % (
                sc['offset'] - rot['offset'], rot['kind'], rot['type']))
        if pos and sk['offset'] < vb['offset']:
            nb = sk['count']
            start = sk['offset'] - nb * 32 - 4
            end = pos['offset'] + nb * 32 + 32
            hdr = vb['offset'] - 12
            L.append("container order: %d bytes of header, then the skeleton (0x%X..0x%X), then %d bytes (%.1f KB) this PMR "
                     "does not describe, then the vertex buffer." % (start, start, end, hdr - end, (hdr - end) / 1024.0))
            L.append("  -> a BBR2 reader needs the real file to learn what those bytes are; the PMR alone cannot say.")
    return L
