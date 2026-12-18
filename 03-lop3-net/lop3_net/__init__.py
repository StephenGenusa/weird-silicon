from .compiler import (
    CompiledLOP3Kernel,
    SassStats,
    analyze_sass_text,
    compile_lop3_net,
    inspect_sass,
    resolve_cuda_tool,
)

try:
    from .layers import (
        LUT3Layer,
        MultiBranchLOP3Net,
        encode_thermometer,
        pack_bits_swar,
        unpack_pred_bits,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "torch":
        raise
