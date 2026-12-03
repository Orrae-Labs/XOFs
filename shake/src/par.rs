//! Many independent SHAKE computations at once, on the widest parallel
//! Keccak backend the CPU supports.

use crate::Shake;
use core::marker::PhantomData;
use hybrid_array::{Array, ArraySize, typenum::Unsigned};
use keccak::{Backend, BackendClosure, Keccak, State1600};
use sponge_cursor::SpongeCursor;

const SHAKE_PAD: u8 = 0x1F;

impl<const RATE: usize> Shake<RATE> {
    /// Computes SHAKE independently for each message, writing the output
    /// for `messages[i]` into `outputs[i]`.
    ///
    /// Each message is the concatenation of its parts. All messages MUST
    /// have the same total length and all outputs the same length; this
    /// lets every lane of a parallel Keccak backend absorb and squeeze in
    /// step. The result for each message is the same as
    /// `Shake::default().chain(parts..).finalize_xof_into(output)`.
    ///
    /// The number of messages need not be a multiple of the backend's
    /// parallel width; a final partial group is padded with unused lanes.
    ///
    /// # Panics
    /// If `messages` and `outputs` differ in length, if the messages or the
    /// outputs are not all of equal length, or if a message's total length
    /// does not fit in `usize` (possible on 32-bit targets when parts repeat
    /// one slice).
    pub fn digest_xof_many<M, P, O>(messages: &[M], outputs: &mut [O])
    where
        M: AsRef<[P]>,
        P: AsRef<[u8]>,
        O: AsMut<[u8]>,
    {
        const { assert!(matches!(RATE, 136 | 168)) }

        assert_eq!(
            messages.len(),
            outputs.len(),
            "one output is required per message"
        );
        let Some(first) = messages.first() else {
            return;
        };
        let msg_len = message_len(first.as_ref());
        assert!(
            messages.iter().all(|m| message_len(m.as_ref()) == msg_len),
            "all messages must have equal length"
        );
        let out_len = outputs.first_mut().map_or(0, |o| o.as_mut().len());
        assert!(
            outputs.iter_mut().all(|o| o.as_mut().len() == out_len),
            "all outputs must have equal length"
        );

        struct Closure<'a, M, P, O, const RATE: usize> {
            messages: &'a [M],
            outputs: &'a mut [O],
            msg_len: usize,
            parts: PhantomData<fn(&P)>,
        }

        impl<M, P, O, const RATE: usize> BackendClosure for Closure<'_, M, P, O, RATE>
        where
            M: AsRef<[P]>,
            P: AsRef<[u8]>,
            O: AsMut<[u8]>,
        {
            #[inline(always)]
            fn call_once<B: Backend>(self) {
                let par_f1600 = B::get_par_f1600();
                let width = B::ParSize1600::USIZE;
                for (msgs, outs) in self
                    .messages
                    .chunks(width)
                    .zip(self.outputs.chunks_mut(width))
                {
                    lanes::<B::ParSize1600, M, P, O, RATE>(par_f1600, msgs, outs, self.msg_len);
                }
            }
        }

        Keccak::new().with_backend(Closure::<M, P, O, RATE> {
            messages,
            outputs,
            msg_len,
            parts: PhantomData,
        });
    }
}

fn message_len<P: AsRef<[u8]>>(parts: &[P]) -> usize {
    parts
        .iter()
        .try_fold(0usize, |len, p| len.checked_add(p.as_ref().len()))
        .expect("message length must fit in usize")
}

/// No-op sponge for [`SpongeCursor`]: lanes are permuted together once
/// every lane has absorbed the block.
fn deferred(_: &mut State1600) {}

/// Absorbs up to `RATE` bytes from `parts`, starting `skip` bytes in.
fn absorb_block<P: AsRef<[u8]>, const RATE: usize>(
    cursor: &mut SpongeCursor<RATE>,
    state: &mut State1600,
    parts: &[P],
    mut skip: usize,
    mut take: usize,
) {
    for part in parts {
        let part = part.as_ref();
        if skip >= part.len() {
            skip -= part.len();
            continue;
        }
        let (_, rest) = part.split_at(skip);
        skip = 0;
        let n = rest.len().min(take);
        let (chunk, _) = rest.split_at(n);
        cursor.absorb_u64_le(state, deferred, chunk);
        take -= n;
        if take == 0 {
            return;
        }
    }
}

/// Hashes up to `ParSize::USIZE` messages, one per lane.
fn lanes<ParSize, M, P, O, const RATE: usize>(
    par_f1600: fn(&mut Array<State1600, ParSize>),
    messages: &[M],
    outputs: &mut [O],
    msg_len: usize,
) where
    ParSize: ArraySize,
    M: AsRef<[P]>,
    P: AsRef<[u8]>,
    O: AsMut<[u8]>,
{
    let mut states = Array::<State1600, ParSize>::default();
    let mut cursors = Array::<SpongeCursor<RATE>, ParSize>::default();

    // Absorb every full block of all lanes, permuting once per block.
    let full_blocks = msg_len / RATE;
    for block in 0..full_blocks {
        for ((state, cursor), msg) in states.iter_mut().zip(&mut cursors).zip(messages) {
            absorb_block(cursor, state, msg.as_ref(), block * RATE, RATE);
        }
        par_f1600(&mut states);
    }

    // Absorb the final partial block and pad.
    let tail = msg_len % RATE;
    for ((state, cursor), msg) in states.iter_mut().zip(&mut cursors).zip(messages) {
        absorb_block(cursor, state, msg.as_ref(), full_blocks * RATE, tail);
        state[tail / 8] ^= u64::from(SHAKE_PAD) << (8 * (tail % 8));
        state[RATE / 8 - 1] ^= 1 << 63;
    }

    // Squeeze: permute, then read up to `RATE` bytes from each lane.
    let out_len = outputs.first_mut().map_or(0, |o| o.as_mut().len());
    for offset in (0..out_len).step_by(RATE) {
        par_f1600(&mut states);
        let n = (out_len - offset).min(RATE);
        for (state, out) in states.iter().zip(outputs.iter_mut()) {
            let (_, dst) = out.as_mut().split_at_mut(offset);
            for (bytes, word) in dst[..n].chunks_mut(8).zip(state) {
                bytes.copy_from_slice(&word.to_le_bytes()[..bytes.len()]);
            }
        }
    }

    // Match `Shake`'s `Drop`: the lanes may hold secret-derived state.
    #[cfg(feature = "zeroize")]
    {
        use digest::zeroize::Zeroize;
        states.iter_mut().for_each(Zeroize::zeroize);
        cursors.iter_mut().for_each(Zeroize::zeroize);
    }
}
