// The same product for many positions at once, as a product of matrices:
// what a batch of positions is evaluated with. Compiled once for each
// weight format that has a `decode16`, after that format's own source. It
// is the CUDA side of kernels/gpu/mm.metal, with the same arguments, jobs
// and tiles, and its own way through a tile.
//
// A block of 256 threads works one tile: TILE_ROWS rows of the weights
// against TILE_PAIRS inputs. Going along the row TILE_K weights at a
// time, the threads decode that piece of each of the tile's rows and
// fetch that piece of each of its inputs into memory the block shares;
// then each thread adds, for one input and eight of the rows, the piece's
// products to the sums it holds. So a weight is decoded once for all of a
// tile's inputs, and an input fetched once for all of its rows.
//
// It is launched as ceil(rows / TILE_ROWS) by `jobs` blocks: a job is up
// to TILE_PAIRS inputs. For a plain matrix job j is inputs 32 j and on;
// with experts it is an entry of the job table.
//
// A format gives
//
//   void decode16(const uchar *row, uint k, float *out)
//
// the sixteen weights from `k`, a multiple of 16, of the row whose bytes
// start at `row`, in order.
//
// A sum here is not added up in a matvec kernel's order, so its last bits
// differ from that kernel's; it does not depend on what else is in the
// tile.

#define TILE_ROWS 64
#define TILE_PAIRS 32
#define TILE_K 32

extern "C" __global__ void matmat(MATVEC_ARGS) {
    // The pieces: a row after the other, and an input after the other.
    __shared__ float sa[TILE_ROWS * TILE_K];
    __shared__ float sb[TILE_PAIRS * TILE_K];

    const uint tid = threadIdx.x;
    const uint job = blockIdx.y;
    uint expert = 0, n = 0, entries = 0;
    if (p.jobs != NONE) {
        const uint *table = ids + p.jobs;
        if (job >= table[0]) {
            return;
        }
        expert = table[1 + 3 * job];
        n = table[2 + 3 * job];
        entries = table[3 + 3 * job];
    } else {
        n = min((uint)TILE_PAIRS, p.batch - TILE_PAIRS * job);
    }
    const uint r0 = blockIdx.x * TILE_ROWS;
    const uint rows = min((uint)TILE_ROWS, p.rows - r0);

    // The first 128 threads decode: two to a row, sixteen weights each.
    // Past the last row a thread repeats it, and nothing reads the result.
    const uint a_row = tid / 2;
    const uint a_half = tid % 2;
    const uchar *row = w + (ulong)expert * p.expert_bytes
        + (ulong)(r0 + min(a_row, rows - 1)) * p.row_bytes;

    // Every thread fetches four values of an input: eight threads to an
    // input; past the last input likewise.
    const uint b_pair = tid / 8;
    const uint b_part = tid % 8;
    const uint b_at = min(b_pair, n - 1);
    const uint b_entry = p.jobs != NONE ? ids[entries + b_at] : TILE_PAIRS * job + b_at;
    const float *input = x + (ulong)(b_entry / p.used) * p.x_step
        + (b_entry % p.used) * p.x_stride + 4 * b_part;

    // And every thread adds up one input against eight of the rows.
    const uint pair = tid % TILE_PAIRS;
    const uint first = 8 * (tid / TILE_PAIRS);
    const bool active = pair < n;
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < p.cols; k += TILE_K) {
        if (tid < 2 * TILE_ROWS) {
            float piece[16];
            const uint ka = k + 16 * a_half;
            if (ka < p.cols) {
                decode16(row, ka, piece);
            } else {
                for (uint i = 0; i < 16; i++) {
                    piece[i] = 0.0f;
                }
            }
            float *to = sa + a_row * TILE_K + 16 * a_half;
            for (uint i = 0; i < 16; i++) {
                to[i] = piece[i];
            }
        }
        {
            const uint kb = k + 4 * b_part;
            float *to = sb + b_pair * TILE_K + 4 * b_part;
            for (uint i = 0; i < 4; i++) {
                to[i] = kb + i < p.cols ? input[k + i] : 0.0f;
            }
        }
        __syncthreads();
        if (active) {
            const float *from_b = sb + pair * TILE_K;
            const float *from_a = sa + first * TILE_K;
            for (uint i = 0; i < TILE_K; i++) {
                const float b = from_b[i];
                for (uint r = 0; r < 8; r++) {
                    sum[r] += from_a[r * TILE_K + i] * b;
                }
            }
        }
        // Not before every thread has used these pieces.
        __syncthreads();
    }

    if (active) {
        const uint entry = p.jobs != NONE ? ids[entries + pair] : TILE_PAIRS * job + pair;
        float *out = y + (ulong)(entry / p.used) * p.y_step + (entry % p.used) * p.rows + r0;
        const float scale = p.scale * scales[expert];
        for (uint r = 0; r < 8; r++) {
            if (first + r < rows) {
                out[first + r] = sum[r] * scale;
            }
        }
    }
}
