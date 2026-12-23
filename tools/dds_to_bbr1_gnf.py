import struct
import sys
import os


def align_up(value, alignment):
    return (value + alignment - 1) & ~(alignment - 1)


def morton_2d(x, y):
    def part1by1(n):
        n &= 0x0000FFFF
        n = (n | (n << 8)) & 0x00FF00FF
        n = (n | (n << 4)) & 0x0F0F0F0F
        n = (n | (n << 2)) & 0x33333333
        n = (n | (n << 1)) & 0x55555555
        return n
    return part1by1(x) | (part1by1(y) << 1)


def transform_ps4_elements(data, width, height, pitch, elem_w, elem_h, elem_bytes, tile_mode=13, to_gnf=True):
    grid_w = max(1, (width + elem_w - 1) // elem_w)
    grid_h = max(1, (height + elem_h - 1) // elem_h)
    pitch_w = max(grid_w, (pitch + elem_w - 1) // elem_w)
    out = bytearray(pitch_w * grid_h * elem_bytes) if to_gnf else bytearray(grid_w * grid_h * elem_bytes)

    # PS4 micro-tile is 8x8 elements
    micro_w = min(8, pitch_w)
    micro_h = min(8, grid_h)
    micro_tile_bytes = micro_w * micro_h * elem_bytes

    # TileMode 14 (2D Thin) groups 8x8 micro-tiles into 4x4 macro-tiles (32x32 elements)
    if tile_mode == 14 and pitch_w >= 32 and grid_h >= 32:
        macro_w = 4
        macro_h = 4
    else:
        macro_w = 1
        macro_h = 1

    micro_cols = max(1, (pitch_w + micro_w - 1) // micro_w)
    micro_rows = max(1, (grid_h + micro_h - 1) // micro_h)
    macro_cols = max(1, (micro_cols + macro_w - 1) // macro_w)
    macro_rows = max(1, (micro_rows + macro_h - 1) // macro_h)
    macro_tile_bytes = macro_w * macro_h * micro_tile_bytes

    for my in range(macro_rows):
        for mx in range(macro_cols):
            macro_base = (my * macro_cols + mx) * macro_tile_bytes
            for sub_y in range(macro_h):
                for sub_x in range(macro_w):
                    tx = mx * macro_w + sub_x
                    ty = my * macro_h + sub_y
                    sub_idx = morton_2d(sub_x, sub_y) if macro_w > 1 else 0
                    tile_base = macro_base + sub_idx * micro_tile_bytes

                    for by in range(micro_h):
                        for bx in range(micro_w):
                            src_x = tx * micro_w + bx
                            src_y = ty * micro_h + by
                            if src_y >= grid_h:
                                continue

                            # Clamp horizontal pitch padding to the rightmost valid block
                            clamped_x = min(src_x, grid_w - 1)
                            linear_idx = (src_y * grid_w + clamped_x) * elem_bytes
                            swizzled_idx = tile_base + morton_2d(bx, by) * elem_bytes

                            if to_gnf:
                                if swizzled_idx + elem_bytes <= len(out) and linear_idx + elem_bytes <= len(data):
                                    out[swizzled_idx:swizzled_idx + elem_bytes] = data[linear_idx:linear_idx + elem_bytes]
                            else:
                                if src_x < grid_w and swizzled_idx + elem_bytes <= len(data) and linear_idx + elem_bytes <= len(out):
                                    out[linear_idx:linear_idx + elem_bytes] = data[swizzled_idx:swizzled_idx + elem_bytes]

    return bytes(out)


def build_gnf_tsharp(width, height, pitch, data_format, data_size,
                     num_format=0x02, tile_mode=13, orig_dw3=None):
    dw0 = 0x00000000
    dw1 = ((num_format & 0x0F) << 24) | ((data_format & 0x3F) << 20) | 0x00000008

    w_m1 = (width - 1) & 0x3FFF
    h_m1 = (height - 1) & 0x3FFF
    dw2 = (h_m1 << 14) | w_m1

    if orig_dw3 is not None:
        dw3 = (orig_dw3 & ~(0x1F << 20)) | ((tile_mode & 0x1F) << 20)
    else:
        if data_format == 1:
            base_dw3 = 0x94000444
        elif data_format == 3:
            base_dw3 = 0x9400050C
        else:
            base_dw3 = 0x94000FAC
        dw3 = (base_dw3 & ~(0x1F << 20)) | ((tile_mode & 0x1F) << 20)

    pitch_m1 = (pitch - 1) & 0x3FFF
    dw4 = pitch_m1 << 13
    dw5 = 0x00000000
    dw6 = 0x00000000
    dw7 = data_size

    return struct.pack("<8I", dw0, dw1, dw2, dw3, dw4, dw5, dw6, dw7)


def dds_to_gnf(dds_path, out_path, force_normal=False):
    with open(dds_path, "rb") as f:
        dds = f.read()

    if dds[:4] != b"DDS ":
        raise ValueError("Invalid DDS file (missing 'DDS ' magic).")

    height, width = struct.unpack_from("<II", dds, 12)
    pf_flags, fourcc, rgb_bitcount = struct.unpack_from("<I4sI", dds, 80)

    # Support DX10 extended DDS headers (148 bytes instead of 128)
    dds_data_offset = 128
    if (pf_flags & 0x04) and fourcc == b"DX10":
        dxgi_format = struct.unpack_from("<I", dds, 128)[0]
        dds_data_offset = 148
        if dxgi_format in (71, 72):       # BC1_UNORM / BC1_UNORM_SRGB
            fourcc = b"DXT1"
        elif dxgi_format in (77, 78):     # BC3_UNORM / BC3_UNORM_SRGB
            fourcc = b"DXT5"

    if width < 4 or height < 4:
        raise ValueError(f"Width and height must be >= 4 (got {width}x{height}).")

    base_name = os.path.splitext(os.path.basename(out_path))[0]
    if base_name.endswith("N") or base_name.endswith("_N") or \
       base_name.lower().endswith("normal"):
        force_normal = True

    orig_vu_prefix = None
    orig_pitch = None
    orig_tile_mode = 13
    orig_num_format = None
    orig_dw3 = None

    if os.path.exists(out_path):
        with open(out_path, "rb") as existing:
            ex = existing.read(0x45)
            idx = ex.find(b"GNF ")
            if idx != -1 and len(ex) >= idx + 0x24:
                if idx >= 0x15:
                    orig_vu_prefix = bytearray(ex[:0x15])
                ex_dw1, ex_dw2, ex_dw3, ex_dw4 = struct.unpack_from("<4I", ex, idx + 0x14)
                orig_num_format = (ex_dw1 >> 24) & 0x0F
                if ((ex_dw1 >> 20) & 0x3F) == 3:
                    force_normal = True
                ex_w = (ex_dw2 & 0x3FFF) + 1
                ex_h = ((ex_dw2 >> 14) & 0x3FFF) + 1
                if ex_w == width and ex_h == height:
                    orig_dw3 = ex_dw3
                    orig_tile_mode = (ex_dw3 >> 20) & 0x1F
                    orig_pitch = ((ex_dw4 >> 13) & 0x3FFF) + 1

    if (pf_flags & 0x04) and fourcc == b"DXT1":
        elem_w, elem_h, elem_bytes, gnf_format, fmt_name = 4, 4, 8, 35, "BC1 (DXT1)"
    elif (pf_flags & 0x04) and fourcc == b"DXT5":
        elem_w, elem_h, elem_bytes, gnf_format, fmt_name = 4, 4, 16, 37, "BC3 (DXT5)"
    elif rgb_bitcount == 8:
        elem_w, elem_h, elem_bytes, gnf_format, fmt_name = 1, 1, 1, 1, "R8/L8 (8-bit)"
    elif rgb_bitcount == 16 and not (pf_flags & 0x04):
        elem_w, elem_h, elem_bytes, gnf_format, fmt_name = 1, 1, 2, 3, "R8G8 Normal (16-bit)"
    elif rgb_bitcount == 32:
        if force_normal:
            elem_w, elem_h, elem_bytes, gnf_format, fmt_name = 1, 1, 2, 3, "R8G8_SNORM Normal"
        else:
            elem_w, elem_h, elem_bytes, gnf_format, fmt_name = 1, 1, 4, 10, "RGBA8 (32-bit)"
    else:
        raise ValueError(
            f"Unsupported DDS format (FourCC={fourcc}, BitCount={rgb_bitcount}).")

    num_format = orig_num_format if orig_num_format is not None else 0x02

    if rgb_bitcount == 32 and gnf_format == 3:
        raw_bgra = dds[dds_data_offset:dds_data_offset + width * height * 4]
        if len(raw_bgra) < width * height * 4:
            raise ValueError("DDS file is truncated.")
        rg = bytearray(width * height * 2)
        rg[0::2] = bytes(b ^ 0x80 for b in raw_bgra[2::4])
        rg[1::2] = bytes(b ^ 0x80 for b in raw_bgra[1::4])
        linear_pixels = bytes(rg)
    else:
        linear_size = (max(1, (width + elem_w - 1) // elem_w) *
                       max(1, (height + elem_h - 1) // elem_h) * elem_bytes)
        linear_pixels = dds[dds_data_offset:dds_data_offset + linear_size]
        if len(linear_pixels) < linear_size:
            raise ValueError("DDS file is truncated.")
        if gnf_format == 10:
            rgba = bytearray(linear_pixels)
            rgba[0::4], rgba[2::4] = linear_pixels[2::4], linear_pixels[0::4]
            linear_pixels = bytes(rgba)

    pitch = orig_pitch if (orig_pitch and orig_pitch >= width) \
        else align_up(width, 8 * elem_w)
    swizzled_pixels = transform_ps4_elements(
        linear_pixels, width, height, pitch, elem_w, elem_h, elem_bytes,
        tile_mode=orig_tile_mode, to_gnf=True
    )
    pixel_data_size = len(swizzled_pixels)

    # Keep the original 21-byte VU prefix completely untouched
    if orig_vu_prefix is not None:
        vu_prefix = orig_vu_prefix
    else:
        vu_prefix = bytearray(bytes.fromhex(
            "000100000001000000020000000200000000000000"))

    gnf_header = bytearray(0x100)
    gnf_header[0x00:0x04] = b"GNF "
    gnf_header[0x04:0x08] = struct.pack("<I", 0xF8)
    gnf_header[0x08:0x0C] = bytes.fromhex("02 01 08 00")
    gnf_header[0x0C:0x10] = struct.pack("<I", 0x100 + pixel_data_size)
    gnf_header[0x10:0x30] = build_gnf_tsharp(
        width, height, pitch, gnf_format, pixel_data_size,
        num_format=num_format, tile_mode=orig_tile_mode, orig_dw3=orig_dw3
    )
    gnf_header[0x30:0x34] = b"USER"

    with open(out_path, "wb") as out:
        out.write(vu_prefix)
        out.write(gnf_header)
        out.write(swizzled_pixels)

    print(f"[DDS -> GNF/BIN] {os.path.basename(dds_path)} "
          f"({width}x{height} pitch={pitch} tile={orig_tile_mode} "
          f"num_fmt={num_format} {fmt_name}) -> "
          f"{os.path.basename(out_path)} ({os.path.getsize(out_path)} bytes)")


def gnf_to_dds(gnf_path, out_path):
    with open(gnf_path, "rb") as f:
        data = f.read()

    gnf_offset = data.find(b"GNF ")
    if gnf_offset == -1:
        raise ValueError("Could not find 'GNF ' magic header in file.")

    dw0, dw1, dw2, dw3, dw4 = struct.unpack_from("<5I", data, gnf_offset + 0x10)
    data_format = (dw1 >> 20) & 0x3F
    width = (dw2 & 0x3FFF) + 1
    height = ((dw2 >> 14) & 0x3FFF) + 1
    tile_mode = (dw3 >> 20) & 0x1F
    pitch = ((dw4 >> 13) & 0x3FFF) + 1
    if pitch < width:
        pitch = width

    if data_format == 35:      # BC1 / DXT1
        elem_w, elem_h, elem_bytes, fmt_name = 4, 4, 8, "BC1 (DXT1)"
    elif data_format == 37:    # BC3 / DXT5
        elem_w, elem_h, elem_bytes, fmt_name = 4, 4, 16, "BC3 (DXT5)"
    elif data_format == 1:     # R8 / L8
        elem_w, elem_h, elem_bytes, fmt_name = 1, 1, 1, "R8/L8 (8-bit)"
    elif data_format == 3:     # R8G8 (Normal Map)
        elem_w, elem_h, elem_bytes, fmt_name = 1, 1, 2, \
            "R8G8 Normal Map (expanded to 32-bit RGBA DDS)"
    elif data_format == 10:    # RGBA8
        elem_w, elem_h, elem_bytes, fmt_name = 1, 1, 4, "RGBA8 (32-bit)"
    else:
        raise ValueError(f"Unsupported GNF DataFormat ID: {data_format}.")

    pixel_offset = gnf_offset + 0x100
    swizzled_size = (max(1, (pitch + elem_w - 1) // elem_w) *
                     max(1, (height + elem_h - 1) // elem_h) * elem_bytes)
    pixel_data_size = (max(1, (width + elem_w - 1) // elem_w) *
                       max(1, (height + elem_h - 1) // elem_h) * elem_bytes)
    swizzled_pixels = data[pixel_offset:pixel_offset + swizzled_size]

    if len(swizzled_pixels) < swizzled_size:
        raise ValueError(
            f"GNF pixel data truncated (expected {swizzled_size} bytes at "
            f"0x{pixel_offset:X}).")

    linear_pixels = transform_ps4_elements(
        swizzled_pixels, width, height, pitch, elem_w, elem_h, elem_bytes,
        tile_mode=tile_mode, to_gnf=False
    )

    if data_format == 3:
        bgra = bytearray(width * height * 4)
        bgra[0::4] = b"\xff" * (width * height)
        bgra[1::4] = bytes(b ^ 0x80 for b in linear_pixels[1::2])
        bgra[2::4] = bytes(b ^ 0x80 for b in linear_pixels[0::2])
        bgra[3::4] = b"\xff" * (width * height)
        linear_pixels = bytes(bgra)
    elif data_format == 10:
        bgra = bytearray(linear_pixels)
        bgra[0::4], bgra[2::4] = linear_pixels[2::4], linear_pixels[0::4]
        linear_pixels = bytes(bgra)

    dds_header = bytearray(128)
    dds_header[0:4] = b"DDS "
    struct.pack_into("<I", dds_header, 4, 124)
    struct.pack_into("<I", dds_header, 12, height)
    struct.pack_into("<I", dds_header, 16, width)
    struct.pack_into("<I", dds_header, 76, 32)
    struct.pack_into("<I", dds_header, 108, 0x1000)

    if data_format in (35, 37):
        struct.pack_into("<I", dds_header, 8, 0x00081007)
        struct.pack_into("<I", dds_header, 20, pixel_data_size)
        struct.pack_into("<I", dds_header, 80, 0x04)
        dds_header[84:88] = b"DXT1" if data_format == 35 else b"DXT5"
    elif data_format == 1:
        struct.pack_into("<I", dds_header, 8, 0x00021007)
        struct.pack_into("<I", dds_header, 20, width)
        struct.pack_into("<I", dds_header, 80, 0x20000)
        struct.pack_into("<I", dds_header, 88, 8)
        struct.pack_into("<I", dds_header, 92, 0xFF)
    elif data_format in (3, 10):
        struct.pack_into("<I", dds_header, 8, 0x00021007)
        struct.pack_into("<I", dds_header, 20, width * 4)
        struct.pack_into("<I", dds_header, 80, 0x41)
        struct.pack_into("<I", dds_header, 88, 32)
        struct.pack_into("<IIII", dds_header, 92,
                         0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)

    with open(out_path, "wb") as out:
        out.write(dds_header)
        out.write(linear_pixels)

    print(f"[GNF/BIN -> DDS] {os.path.basename(gnf_path)} "
          f"({width}x{height} pitch={pitch} tile={tile_mode} {fmt_name}) -> "
          f"{os.path.basename(out_path)}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]

    if len(args) < 1:
        print("Usage: python dds_to_bbr1_gnf.py "
              "<input.dds|input.gnf|input.bin> [output] [--normal]")
        sys.exit(1)

    inp = args[0]
    ext = os.path.splitext(inp)[1].lower()
    is_norm = "--normal" in flags

    if ext == ".dds":
        outp = args[1] if len(args) >= 2 else os.path.splitext(inp)[0] + ".gnf"
        dds_to_gnf(inp, outp, force_normal=is_norm)
    elif ext in (".gnf", ".bin"):
        outp = args[1] if len(args) >= 2 else os.path.splitext(inp)[0] + ".dds"
        gnf_to_dds(inp, outp)
    else:
        print("Error: Input file must end with .dds, .gnf, or .bin")
        sys.exit(1)