#![no_main]

use libfuzzer_sys::fuzz_target;
use proto::{transport_parameters::TransportParameters, Side};

fuzz_target!(|data: &[u8]| {
    for side in [Side::Client, Side::Server] {
        let _ = TransportParameters::read(side, &mut &*data);
        // Reach each FEC value codec directly without requiring random parameter IDs.
        for id in [
            0x80, 0xfe, 0xce, 0x01, 0x80, 0xfe, 0xcd, 0x02, 0x80, 0xfe, 0xcb, 0x02,
        ]
        .chunks_exact(4)
        {
            let mut parameter = id.to_vec();
            let mut length = [0u8; 8];
            let size = match data.len() {
                0..64 => 1,
                64..16384 => 2,
                16384..1073741824 => 4,
                _ => 8,
            };
            let encoded = (data.len() as u64)
                | match size {
                    1 => 0,
                    2 => 1 << 14,
                    4 => 2 << 30,
                    _ => 3 << 62,
                };
            length.copy_from_slice(&encoded.to_be_bytes());
            parameter.extend_from_slice(&length[8 - size..]);
            parameter.extend_from_slice(data);
            let _ = TransportParameters::read(side, &mut parameter.as_slice());
        }
    }
});
