//! `digest_xof_many` must equal the scalar SHAKE result for every message.
#![cfg(feature = "parallel")]

use shake::{ExtendableOutput, Shake256, Update};

fn message(i: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|j| (i * 131 + j * 7 + len).to_le_bytes()[0])
        .collect()
}

fn check<const RATE: usize>()
where
    shake::Shake<RATE>: Default + Update + ExtendableOutput,
{
    for count in [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 67] {
        for msg_len in [
            0,
            1,
            7,
            8,
            31,
            32,
            96,
            128,
            RATE - 1,
            RATE,
            RATE + 1,
            2 * RATE + 5,
            2208,
        ] {
            for out_len in [0, 16, 32, 49, RATE, RATE + 3, 3 * RATE + 1] {
                let msgs: Vec<Vec<u8>> = (0..count).map(|i| message(i, msg_len)).collect();
                // Split each message into uneven parts.
                let parts: Vec<[&[u8]; 3]> = msgs
                    .iter()
                    .map(|m| {
                        let (a, rest) = m.split_at(m.len() / 3);
                        let (b, c) = rest.split_at(rest.len() / 2);
                        [a, b, c]
                    })
                    .collect();
                let mut outs = vec![vec![0u8; out_len]; count];
                shake::Shake::<RATE>::digest_xof_many(&parts, &mut outs);
                for (m, out) in msgs.iter().zip(&outs) {
                    let mut expected = vec![0u8; out_len];
                    shake::Shake::<RATE>::default()
                        .chain(m)
                        .finalize_xof_into(&mut expected);
                    assert_eq!(
                        out, &expected,
                        "count={count} msg_len={msg_len} out_len={out_len}"
                    );
                }
            }
        }
    }
}

#[test]
fn digest_xof_many_matches_scalar_shake256() {
    check::<136>();
}

#[test]
fn digest_xof_many_matches_scalar_shake128() {
    check::<168>();
}

#[test]
#[should_panic(expected = "all messages must have equal length")]
fn digest_xof_many_rejects_unequal_messages() {
    let msgs: [[&[u8]; 1]; 2] = [[b"ab"], [b"abc"]];
    let mut outs = [[0u8; 32]; 2];
    Shake256::digest_xof_many(&msgs, &mut outs);
}

/// A message whose parts total more than `usize::MAX` bytes must be refused,
/// not hashed with a wrapped length. Reachable only on 32-bit targets, where
/// 4096 views of one 1 MiB buffer total 4 GiB.
#[test]
#[cfg(target_pointer_width = "32")]
#[should_panic(expected = "message length must fit in usize")]
fn digest_xof_many_rejects_message_longer_than_usize() {
    let buf = vec![0x42u8; 1 << 20];
    let msg: Vec<&[u8]> = vec![&buf[..]; 4096];
    let mut outs = [[0u8; 32]; 1];
    Shake256::digest_xof_many(&[msg], &mut outs);
}
