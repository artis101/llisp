// The same product for many positions at once, as a product of matrices:
// what a batch of positions is evaluated with. Compiled once for each
// weight format that has a `decode16`, after that format's own source. It
// is the CUDA side of kernels/gpu/mm.metal, with the same arguments and
// jobs, and its own tiles and way through one.
//
// A block of 256 threads works one tile: TILE_ROWS rows of the weights
// against TILE_PAIRS inputs. Going along the row TILE_K weights at a
// time, the threads decode that piece of each of the tile's rows and
// fetch that piece of each of its inputs into memory the block shares;
// then each thread adds, for four of the rows and four of the inputs, the
// piece's products to the sixteen sums it holds. So a weight is decoded
// once for all of a tile's inputs, an input fetched once for all of its
// rows, and a thread reads eight values for sixteen products.
//
// The shared pieces are kept a column after the other (all rows' weight
// k, then all rows' weight k + 1), so the threads of a warp read
// neighbouring words, or the same one, and never queue for a bank.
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

#define TILE_ROWS 128
#define TILE_PAIRS 32
#define TILE_K 32

extern "C" __global__ void matmat(MATVEC_ARGS) {
    // The pieces: sa[k][row] and sb[k][pair].
    __shared__ __align__(16) float sa[TILE_K * TILE_ROWS];
    __shared__ __align__(16) float sb[TILE_K * TILE_PAIRS];

    const uint tid = threadIdx.x;
    const uint job = blockIdx.y;
    uint expert = 0, n = 0, entries = 0;
    if (p.jobs != NONE) {
        const uint *table = ids + p.jobs;
        if (job >= table[0]) {
            return;
        }
        expert = table[1 + 3 * job];
        // Never more than a tile holds, whatever the table says.
        n = min(table[2 + 3 * job], (uint)TILE_PAIRS);
        if (n == 0) {
            return;
        }
        entries = table[3 + 3 * job];
    } else {
        n = min((uint)TILE_PAIRS, p.batch - TILE_PAIRS * job);
    }
    const uint r0 = blockIdx.x * TILE_ROWS;
    const uint rows = min((uint)TILE_ROWS, p.rows - r0);

    // Every thread decodes sixteen weights: two threads to a row. Past
    // the last row a thread repeats it, and nothing reads the result.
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

    // And every thread adds up four inputs against four of the rows.
    const uint pair = 4 * (tid % 8);
    const uint first = 4 * (tid / 8);
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = s0, s2 = s0, s3 = s0;

    for (uint k = 0; k < p.cols; k += TILE_K) {
        for (uint h = a_half; h < TILE_K / 16; h += 2) {
            float piece[16];
            const uint ka = k + 16 * h;
            if (ka < p.cols) {
                decode16(row, ka, piece);
            } else {
                for (uint i = 0; i < 16; i++) {
                    piece[i] = 0.0f;
                }
            }
            float *to = sa + (16 * h) * TILE_ROWS + a_row;
            for (uint i = 0; i < 16; i++) {
                to[i * TILE_ROWS] = piece[i];
            }
        }
        for (uint part = 4 * b_part; part < TILE_K; part += 32) {
            float *to = sb + part * TILE_PAIRS + b_pair;
            for (uint i = 0; i < 4; i++) {
                to[i * TILE_PAIRS] = k + part + i < p.cols ? input[k + part - 4 * b_part + i] : 0.0f;
            }
        }
        __syncthreads();
        const float4 *from_a = (const float4 *)(sa + first);
        const float4 *from_b = (const float4 *)(sb + pair);
        #pragma unroll
        for (uint i = 0; i < TILE_K; i++) {
            const float4 a = from_a[i * (TILE_ROWS / 4)];
            const float4 b = from_b[i * (TILE_PAIRS / 4)];
            s0.x += a.x * b.x; s0.y += a.y * b.x; s0.z += a.z * b.x; s0.w += a.w * b.x;
            s1.x += a.x * b.y; s1.y += a.y * b.y; s1.z += a.z * b.y; s1.w += a.w * b.y;
            s2.x += a.x * b.z; s2.y += a.y * b.z; s2.z += a.z * b.z; s2.w += a.w * b.z;
            s3.x += a.x * b.w; s3.y += a.y * b.w; s3.z += a.z * b.w; s3.w += a.w * b.w;
        }
        // Not before every thread has used these pieces.
        __syncthreads();
    }

    const float scale = p.scale * scales[expert];
    const float4 sums[4] = {s0, s1, s2, s3};
    for (uint q = 0; q < 4; q++) {
        if (pair + q >= n) {
            break;
        }
        const uint entry = p.jobs != NONE ? ids[entries + pair + q] : TILE_PAIRS * job + pair + q;
        float *out = y + (ulong)(entry / p.used) * p.y_step + (entry % p.used) * p.rows + r0 + first;
        const float got[4] = {sums[q].x, sums[q].y, sums[q].z, sums[q].w};
        for (uint r = 0; r < 4; r++) {
            if (first + r < rows) {
                out[r] = got[r] * scale;
            }
        }
    }
}
