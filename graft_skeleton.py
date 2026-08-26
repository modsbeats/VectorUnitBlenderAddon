#!/usr/bin/env python3
"""
graft_skeleton.py -- transplants the bone table (and trailing skeleton
bounding-box footer) from a known-good original VuAnimatedModelAsset .bin
onto a re-exported/modified version that has the SAME mesh vertex format
and SAME bone count, but a different (or missing) skeleton section.

WHY THIS EXISTS:
Comparing an original Bunny.bin against a BBR APF Studio re-export (mesh
swapped for a custom model) showed two concrete problems with the
re-export, confirmed by decoding both files' bone tables:

  1. 39 of the 40 bones have a different bind-pose translation/rotation
     in the re-export -- the tool recomputes the skeleton's bind pose on
     every export, even for a tiny edit, rather than preserving it.
  2. The original file has a 32-byte trailing footer after the bone table
     -- confirmed (bit-exact) to be the skeleton's bounding box
     (min.xyz + pad, max.xyz + pad). The re-exported file is missing this
     footer entirely; it just ends right after the bone table.

Either of these could plausibly cause a crash: a shifted skeleton
mismatched against externally-stored animation data, or a loader reading
32 bytes past the end of a buffer that doesn't have them.

This script keeps the CUSTOM mesh (geometry/UVs/weights) from the
modified file, but replaces its entire skeleton section (bone table +
footer) with the byte-exact skeleton section from the original file --
isolating whether restoring the original skeleton section resolves the
crash.

USAGE:
    python3 graft_skeleton.py <original.bin> <modified.bin> <output.bin>

Requires both files to use the confirmed VuAnimatedModelAsset render-mesh
format (see vu_bin_importer_exporter_by_antothegoanimator.py's format notes) and to have the SAME bone
count in both bone tables (a hard requirement -- if the modded file's
skeleton has a different number of bones than the original, this can't
safely graft one onto the other, since vertex joint indices are assigned
against a specific bone ordering).
"""
import struct
import sys
import re
import os


def u32(data, pos):
    return struct.unpack_from('<I', data, pos)[0]


# Reuse the ACTUAL, tested mesh-chunk finder from vu_bin_importer.py rather
# than re-deriving the heuristic from memory -- pulls the live function
# source out of that file so this script can never silently drift out of
# sync with the real, verified implementation.
def _load_find_render_mesh_chunks():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, 'vu_bin_importer_exporter_by_antothegoanimator.py'),
        '/mnt/user-data/uploads/vu_bin_importer_exporter_by_antothegoanimator.py',
    ]
    src = None
    for c in candidates:
        if os.path.exists(c):
            src = open(c).read()
            break
    if src is None:
        raise RuntimeError("Couldn't find vu_bin_importer_exporter_by_antothegoanimator.py to borrow its mesh-chunk finder from.")
    ns = {'struct': struct}
    for name in ('try_parse_bone_table', 'find_render_mesh_chunks'):
        m = re.search(rf'^def {name}\(.*?\n(?=^def |^class |\Z)', src, re.M | re.S)
        exec(compile(m.group(0), name, 'exec'), ns)
    return ns['find_render_mesh_chunks']


_find_render_mesh_chunks = _load_find_render_mesh_chunks()


def find_render_mesh_end(data, search_window=4096):
    """Locates the byte offset where the render-mesh vertex+index data
    ends (i.e. where a bone table, if any, would start)."""
    chunks = _find_render_mesh_chunks(data, search_window=search_window)
    if not chunks:
        return None
    return chunks[0]['idx_end']


def get_bone_table_span(data, table_start):
    """Returns (bone_count, table_end) for the bone table starting at
    table_start, or None if it doesn't look like a valid bone table."""
    if table_start + 4 > len(data):
        return None
    count = u32(data, table_start)
    if not (0 < count < 500):
        return None
    pos = table_start + 4
    pos += count * 32  # names
    pos += count * 4   # parent indices
    pos += count * 32  # translation+quat+scale
    if pos > len(data):
        return None
    return count, pos


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)

    orig_path, mod_path, out_path = sys.argv[1:4]
    orig = open(orig_path, 'rb').read()
    mod = open(mod_path, 'rb').read()

    orig_mesh_end = find_render_mesh_end(orig)
    mod_mesh_end = find_render_mesh_end(mod)
    if orig_mesh_end is None or mod_mesh_end is None:
        print("ERROR: couldn't locate the render-mesh data in one of the files "
              "(this script only handles the confirmed VuAnimatedModelAsset format).")
        sys.exit(1)

    orig_bones = get_bone_table_span(orig, orig_mesh_end)
    mod_bones = get_bone_table_span(mod, mod_mesh_end)
    if orig_bones is None or mod_bones is None:
        print("ERROR: couldn't locate a bone table right after the mesh in one of the files.")
        sys.exit(1)

    orig_count, orig_table_end = orig_bones
    mod_count, mod_table_end = mod_bones

    if orig_count != mod_count:
        print(f"ERROR: bone count differs ({orig_count} in original vs {mod_count} in "
              f"modified) -- can't safely graft one skeleton section onto the other, "
              f"since per-vertex joint indices in the modified mesh are assigned "
              f"against ITS OWN bone ordering.")
        sys.exit(1)

    # Everything from the original's bone-table start to end of file --
    # this includes the bone table itself AND the trailing skeleton bbox
    # footer (if present), whatever its exact length turns out to be.
    orig_skeleton_section = orig[orig_mesh_end:]

    # Everything up to (not including) the modified file's own bone table --
    # i.e. materials, paths, and the actual custom mesh data.
    mod_mesh_section = mod[:mod_mesh_end]

    result = mod_mesh_section + orig_skeleton_section

    with open(out_path, 'wb') as f:
        f.write(result)

    print(f"Wrote {out_path}")
    print(f"  Custom mesh kept from: {mod_path} ({mod_mesh_end} bytes)")
    print(f"  Skeleton section grafted from: {orig_path} "
          f"({len(orig_skeleton_section)} bytes, {orig_count} bones, "
          f"includes trailing footer if the original had one)")
    print(f"  Output size: {len(result)} bytes")


if __name__ == '__main__':
    main()
