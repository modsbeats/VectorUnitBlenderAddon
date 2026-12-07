"""
Vector Unit material (VuMaterialAsset): lossless split into editable shader text + raw remainder.

  4 x { u32 length , bytes }   sections 0..2 are GLSL source (shader variants), section 3 is a small binary blob
  remainder                    parameter / texture table (kept raw; strings inside are listed for information)
"""
import base64
import re
import struct


def read_material(d):
    o = 0
    secs = []
    for _ in range(4):
        if o + 4 > len(d):
            raise ValueError("not a material file")
        n = struct.unpack_from('<I', d, o)[0]
        if n > len(d) - o - 4:
            raise ValueError("not a material file")
        secs.append(d[o + 4:o + 4 + n]); o += 4 + n
    rest = d[o:]
    texts = []
    for s in secs[:3]:
        try:
            t = s.decode('utf-8')
        except UnicodeDecodeError:
            raise ValueError("shader section is not UTF-8 text")
        texts.append(t)
    glsl = texts[0]
    if len(glsl) < 20 or not any(k in glsl for k in ('void main', 'uniform ', 'attribute ', 'varying ', 'precision ')):
        raise ValueError("not a material file (no GLSL in the first section)")
    return {'shaders': texts, 'blob': secs[3], 'rest': rest}


def write_material(m):
    out = bytearray()
    for t in m['shaders']:
        b = t.encode('utf-8'); out += struct.pack('<I', len(b)) + b
    out += struct.pack('<I', len(m['blob'])) + m['blob']
    return bytes(out) + m['rest']


def to_json_obj(m):
    return {'vu_type': 'material', 'shader_0': m['shaders'][0], 'shader_1': m['shaders'][1], 'shader_2': m['shaders'][2],
            'blob_base64': base64.b64encode(m['blob']).decode('ascii'),
            'parameters_base64': base64.b64encode(m['rest']).decode('ascii'),
            'info_strings_in_parameters': [s.decode('latin1') for s in re.findall(rb'[ -~]{4,}', m['rest'])]}


def from_json_obj(o):
    return {'shaders': [o['shader_0'], o['shader_1'], o['shader_2']], 'blob': base64.b64decode(o['blob_base64']),
            'rest': base64.b64decode(o['parameters_base64'])}
