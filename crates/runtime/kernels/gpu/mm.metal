// The same product for many positions at once, as a product of matrices:
// what a batch of positions is evaluated with. Compiled once for each
// weight format that has a `decode16` (see below), after that format's
// own source.
//
// Where a matvec kernel walks one row for one input, this one works a
// tile at a time: TILE_ROWS rows of the weights against TILE_PAIRS inputs,
// one threadgroup of four SIMD groups per tile. Going along the row
// TILE_K weights at a time, the threads decode that piece of each of the
// tile's rows and fetch that piece of each of its inputs into memory the
// threadgroup shares, and the SIMD groups multiply the two pieces as
// 8 x 8 matrices and add the result to what they hold. So a weight is
// decoded once for all of a tile's inputs, and an input fetched once for
// all of its rows. The layout is that of ggml's kernel_mul_mm (ggml-metal,
// mul_mm.metal, MIT), in single precision unless TILE_HALF says otherwise.
//
// The buffers and parameters are the matvec kernels'. It is dispatched as
// ceil(rows / TILE_ROWS) by `jobs` threadgroups: a job is up to TILE_PAIRS
// inputs. For a plain matrix job j is positions 32 j and on; with experts
// it is an entry of the job table, which then has at most TILE_PAIRS
// pairs to a job.
//
// A format gives
//
//   void decode16(device const uchar *row, uint k, thread float4x4 &out)
//
// the sixteen weights from `k`, a multiple of 16, of the row whose bytes
// start at `row`: weight k + i in out[i / 4][i % 4].
//
// A sum here is not added up in a matvec kernel's order, so its last
// bits differ from that kernel's; it does not depend on what else is in
// the tile.

#define TILE_ROWS 64
#define TILE_PAIRS 32
#define TILE_K 32

// With TILE_HALF defined, the pieces are kept and multiplied as halves and
// only the sums are floats, as ggml does it: faster, and a weight and an
// input each keep eleven bits, so a sum is good to about three digits. An
// input past a half's range, 65504, becomes infinite.
#ifdef TILE_HALF
typedef half tile_t;
typedef simdgroup_half8x8 tile8x8;
typedef packed_half4 tile4;
typedef half4 tile_v4;
#else
typedef float tile_t;
typedef simdgroup_float8x8 tile8x8;
typedef packed_float4 tile4;
typedef float4 tile_v4;
#endif

kernel void matmat(device const uchar *w [[buffer(0)]],
                   device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]],
                   constant MatvecParams &p [[buffer(3)]],
                   device const uint *ids [[buffer(4)]],
                   device const float *scales [[buffer(5)]],
                   uint3 group [[threadgroup_position_in_grid]],
                   ushort tid [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]]) {
    // Pieces of the tile's rows and of its inputs, as 8 x 8 blocks: for
    // the rows, block 8 a + b is weights 8 a .. 8 a + 7 of rows
    // 8 b .. 8 b + 7, a weight after the other; for the inputs, block
    // 4 a + b is values 8 a .. 8 a + 7 of inputs 8 b .. 8 b + 7, an input
    // after the other.
    threadgroup tile_t sa[TILE_ROWS * TILE_K];
    threadgroup tile_t sb[TILE_PAIRS * TILE_K];
    threadgroup float sc[TILE_ROWS * TILE_PAIRS];

    const uint job = group.y;
    uint expert = 0, n = 0, entries = 0;
    if (p.jobs != NONE) {
        device const uint *table = ids + p.jobs;
        if (job >= table[0]) {
            return;
        }
        expert = table[1 + 3 * job];
        // Never more than a tile holds, whatever the table says.
        n = min(table[2 + 3 * job], uint(TILE_PAIRS));
        if (n == 0) {
            return;
        }
        entries = table[3 + 3 * job];
    } else {
        n = min(uint(TILE_PAIRS), p.batch - TILE_PAIRS * job);
    }
    const uint r0 = group.x * TILE_ROWS;
    const uint rows = min(uint(TILE_ROWS), p.rows - r0);

    // Two threads to a row, sixteen weights each. Past the last row a
    // thread repeats it, and what it computes is not written.
    const uint a_row = tid / 2;
    const uint a_half = tid % 2;
    device const uchar *row = w + ulong(expert) * p.expert_bytes
        + ulong(r0 + min(a_row, rows - 1)) * p.row_bytes;

    // Four threads to an input, eight values each; past the last input
    // likewise.
    const uint b_pair = tid / 4;
    const uint b_part = tid % 4;
    const uint b_at = min(b_pair, n - 1);
    const uint b_entry = p.jobs != NONE ? ids[entries + b_at] : TILE_PAIRS * job + b_at;
    device const float *input = x + ulong(b_entry / p.used) * p.x_step
        + (b_entry % p.used) * p.x_stride + 8 * b_part;

    tile8x8 ma[4];
    tile8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (uint i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    // SIMD groups 0 and 1 have the first sixteen inputs against the first
    // and last 32 rows, groups 2 and 3 the other sixteen, each as two
    // blocks of eight inputs. A job need not have them all, and a block
    // with no input is left out.
    const uint mine = n - min(n, 16 * uint(sg / 2));
    const bool active = mine > 0;
    // Said as a flag and not a count, so that every loop below has a
    // length the compiler knows and unrolls.
    const bool both = mine > 8;

    for (uint k = 0; k < p.cols; k += TILE_K) {
        float4x4 piece;
        const uint ka = k + 16 * a_half;
        if (ka < p.cols) {
            decode16(row, ka, piece);
        } else {
            piece = float4x4(0.0f);
        }
        float4 lo = float4(0.0f), hi = float4(0.0f);
        const uint kb = k + 8 * b_part;
        if (kb + 8 <= p.cols) {
            x8(input + k, lo, hi);
        } else {
            for (uint i = 0; kb + i < p.cols && i < 8; i++) {
                if (i < 4) {
                    lo[i] = input[k + i];
                } else {
                    hi[i - 4] = input[k + i];
                }
            }
        }
        // Not before every SIMD group has taken the last pieces.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup tile_t *to_a = sa + 64 * (16 * a_half + a_row / 8) + a_row % 8;
        for (uint i = 0; i < 16; i++) {
            *(to_a + 64 * 8 * (i / 8) + 8 * (i % 8)) = tile_t(piece[i / 4][i % 4]);
        }
        threadgroup tile_t *to_b = sb + 64 * (4 * b_part + b_pair / 8) + 8 * (b_pair % 8);
        *(threadgroup tile4 *)to_b = tile_v4(lo);
        *(threadgroup tile4 *)(to_b + 4) = tile_v4(hi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            threadgroup const tile_t *from_a = sa + 4 * 64 * (sg % 2);
            threadgroup const tile_t *from_b = sb + 2 * 64 * (sg / 2);
            for (uint step = 0; step < TILE_K / 8; step++) {
                simdgroup_barrier(mem_flags::mem_none);
                for (uint i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], from_a + 64 * i, 8, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_load(mb[0], from_b, 8, 0, false);
                if (both) {
                    simdgroup_load(mb[1], from_b + 64, 8, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
                for (uint i = 0; i < 4; i++) {
                    simdgroup_multiply_accumulate(mc[i], mb[0], ma[i], mc[i]);
                }
                if (both) {
                    for (uint i = 0; i < 4; i++) {
                        simdgroup_multiply_accumulate(mc[4 + i], mb[1], ma[i], mc[4 + i]);
                    }
                }
                from_a += 8 * 64;
                from_b += 4 * 64;
            }
        }
    }

    // The sums, an input after the other, into the shared memory, and
    // from there each to where its position keeps it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
        threadgroup float *sums = sc + 32 * (sg % 2) + 16 * (sg / 2) * TILE_ROWS;
        for (uint i = 0; i < 4; i++) {
            simdgroup_store(mc[i], sums + 8 * i, TILE_ROWS, 0, false);
        }
        if (both) {
            for (uint i = 0; i < 4; i++) {
                simdgroup_store(mc[4 + i], sums + 8 * i + 8 * TILE_ROWS, TILE_ROWS, 0, false);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pair = tid % TILE_PAIRS;
    const uint first = 16 * (tid / TILE_PAIRS);
    if (pair < n) {
        const uint entry = p.jobs != NONE ? ids[entries + pair] : TILE_PAIRS * job + pair;
        device float *out = y + ulong(entry / p.used) * p.y_step + (entry % p.used) * p.rows + r0;
        const float scale = p.scale * scales[expert];
        for (uint i = first; i < first + 16 && i < rows; i++) {
            out[i] = sc[pair * TILE_ROWS + i] * scale;
        }
    }
}
