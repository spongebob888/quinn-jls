#!/usr/bin/env python3
"""Narrow draft-04 compatibility and separately labeled private test observation.

Stock receives observation only. Patched additionally recognizes valid capabilities
when the legacy version parameter is absent. No wire formats or codes are changed.
"""
import argparse
from pathlib import Path


def replace(path, old, new):
    text = path.read_text()
    if new in text:
        return
    if text.count(old) != 1:
        raise RuntimeError(f"pinned source mismatch: {path}: {old[:80]!r}")
    path.write_text(text.replace(old, new, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--instrument-only", action="store_true")
    args = parser.parse_args()
    transport = args.source / "src/transport"
    # TEST INSTRUMENTATION, applied identically to both profiles. Observe known
    # plaintext frame flags paired with exact encrypted bytes before socket I/O.
    replace(transport / "xqc_packet_parser.c",
            "    packet_out->po_enc_size = *enc_pkt_len;\n    return XQC_OK;",
            """    packet_out->po_enc_size = *enc_pkt_len;
    /* PRIVATE FEC INTEROP OBSERVER: not an upstream protocol change. */
    if (packet_out->po_pkt.pkt_type == XQC_PTYPE_SHORT_HEADER) {
        extern void quinn_fec_test_observe(const unsigned char *, size_t, int, int);
        quinn_fec_test_observe(enc_pkt, *enc_pkt_len,
            !!(packet_out->po_frame_types & XQC_FRAME_BIT_SID),
            !!(packet_out->po_frame_types & XQC_FRAME_BIT_REPAIR_SYMBOL));
    }
    return XQC_OK;""")
    if args.instrument_only:
        return
    params = transport / "xqc_transport_params.c"
    replace(transport / "xqc_transport_params.h",
            "    xqc_fec_version_t       fec_version;",
            "    xqc_fec_version_t       fec_version;\n    uint8_t                 quinn_test_legacy_fec_present;\n    uint8_t                 quinn_test_source_size_present;")
    replace(params, "    switch (param_type) {\n    case XQC_TRANSPORT_PARAM_FEC_VERSION_02:",
            "    if (params->quinn_test_legacy_fec_present) { return -XQC_TLS_MALFORMED_TRANSPORT_PARAM; }\n    params->quinn_test_legacy_fec_present = 1;\n    switch (param_type) {\n    case XQC_TRANSPORT_PARAM_FEC_VERSION_02:")
    replace(params, "    params->fec_version = XQC_ERR_FEC_VERSION;\n    params->fec_max_symbols_num = 0;",
            "    params->fec_version = XQC_ERR_FEC_VERSION;\n    params->quinn_test_legacy_fec_present = 0;\n    params->quinn_test_source_size_present = 0;\n    params->fec_max_symbols_num = 0;")
    replace(params, "    XQC_DECODE_VINT_VALUE(&params->fec_max_symbols_num, p, end);",
            """    if (params->quinn_test_source_size_present) { return -XQC_TLS_MALFORMED_TRANSPORT_PARAM; }
    params->quinn_test_source_size_present = 1;
    ssize_t nread = xqc_vint_read(p, end, &params->fec_max_symbols_num);
    if (nread < 0 || p + nread != end || params->fec_max_symbols_num == 0
        || params->fec_max_symbols_num > XQC_FEC_MAX_SYMBOL_NUM_PBLOCK) {
        return -XQC_TLS_MALFORMED_TRANSPORT_PARAM;
    }
    return XQC_OK;""")
    # Require fully valid lists; do not turn malformed input into capabilities.
    replace(params, "    *schemes_num = num;\n    return XQC_OK;",
            "    if (p != end) { return -XQC_TLS_MALFORMED_TRANSPORT_PARAM; }\n    *schemes_num = num;\n    return XQC_OK;")
    for direction in ["encoder", "decoder"]:
        enabled = "encode" if direction == "encoder" else "decode"
        old = f"    xqc_int_t ret = xqc_decode_fec_schemes(p, end, params->fec_{direction}_schemes,"
        new = f"    if (params->enable_{enabled}_fec) {{ return -XQC_TLS_MALFORMED_TRANSPORT_PARAM; }}\n" + old
        replace(params, old, new)
    # Existing version-based negotiation and block-code initialization are used
    # unchanged. Explicit old/unsupported versions never reach this branch.
    replace(params, "    /* draft-ietf-quic-receive-ts-04, Section 6: order is immaterial. */",
            """#ifdef XQC_ENABLE_FEC
    /* TEST COMPATIBILITY: valid draft capabilities, absent legacy version. */
    if (!params->quinn_test_legacy_fec_present
        && params->fec_encoder_schemes_num > 0
        && !params->quinn_test_source_size_present) {
        return -XQC_TLS_MALFORMED_TRANSPORT_PARAM;
    }
    if (!params->quinn_test_legacy_fec_present
        && (params->fec_decoder_schemes_num > 0
            || (params->fec_encoder_schemes_num > 0
                && params->fec_max_symbols_num > 0
                && params->fec_max_symbols_num <= XQC_FEC_MAX_SYMBOL_NUM_PBLOCK)))
    {
        params->fec_version = XQC_FEC_02;
    }
#endif
    /* draft-ietf-quic-receive-ts-04, Section 6: order is immaterial. */""")


if __name__ == "__main__":
    main()
