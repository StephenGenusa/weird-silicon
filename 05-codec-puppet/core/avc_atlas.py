"""Minimal H.264 Baseline Annex B bitstream and lossless I_PCM primitives."""


def u(v, n):
    assert 0 <= v < (1 << n), f"u({v}, {n}) out of range"
    return format(v, f"0{n}b")


def ue(v):
    assert v >= 0, f"ue({v}) requires v >= 0"
    k = (v + 1).bit_length() - 1
    return "0" * k + format(v + 1, f"0{k + 1}b")


def se(v):
    return ue(2 * v - 1 if v > 0 else -2 * v)


def end(bits):
    bits += "1" + "0" * ((-len(bits) - 1) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def nal(header, rbsp):
    out = bytearray([0, 0, 0, 1, header])
    zeros = 0
    for b in rbsp:
        if zeros == 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


# PPS: pps_id=0, sps_id=0, CAVLC, 1 slice group, 2 L0 refs, 1 L1 ref,
# no weighted pred, qp_init=26, deblocking_filter_control_present=1.
PPS = nal(0x68, end(ue(0) * 2 + "00" + ue(0) + ue(1) + ue(0) + "000" + se(0) * 3 + "100"))


def iframe(idr, blocks):
    """Encode a lossless I_PCM I-slice (IDR ref 0 when idr=True, non-IDR ref 1 when idr=False)."""
    hdr = (
        ue(0)
        + ue(2)
        + ue(0)
        + u(0 if idr else 1, 4)
        + (ue(0) if idr else "")
        + u(0 if idr else 2, 16)
        + ("00" if idr else "0")
        + se(0)
        + ue(1)
    )
    buf = bytearray()
    bits = hdr
    for blk in blocks:
        assert len(blk) == 384, f"expected 384-byte YUV420 macroblock, got {len(blk)}"
        bits += ue(25)  # I_PCM
        bits += "0" * (-len(bits) % 8)  # pcm_alignment_zero_bit
        buf.extend(int(bits, 2).to_bytes(len(bits) // 8, "big"))
        buf.extend(blk)
        bits = ""
    buf.append(0x80)  # rbsp_trailing_bits (already byte-aligned)
    return nal(0x65 if idr else 0x41, bytes(buf))
