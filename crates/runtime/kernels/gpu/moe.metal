// The two small steps between the expert products, so that one position's
// whole feed-forward stays on the device.

struct SituParams {
    uint experts;   // how many experts were chosen
    uint n_ff;      // the hidden width of one
    float beta;
    float linear;
};

// in:  `experts` runs of 2 * n_ff: the gate half, then the up half
// out: `experts` runs of n_ff
// out = beta * tanh(gate / beta) * sigmoid(gate) * linear * tanh(up / linear)
kernel void situ(device const float *in [[buffer(0)]],
                 device float *out [[buffer(1)]],
                 constant SituParams &p [[buffer(2)]],
                 uint at [[thread_position_in_grid]]) {
    if (at >= p.experts * p.n_ff) {
        return;
    }
    const uint expert = at / p.n_ff;
    const uint i = at % p.n_ff;
    const float gate = in[expert * 2 * p.n_ff + i];
    const float up = in[expert * 2 * p.n_ff + p.n_ff + i];
    const float act = tanh(gate * (1.0f / p.beta)) * p.beta * (1.0f / (1.0f + exp(-gate)));
    out[at] = act * (tanh(up * (1.0f / p.linear)) * p.linear);
}

struct MixParams {
    uint experts;
    uint width;
};

// in:      `experts` runs of `width`
// weights: one per expert
// out:     `width` floats, the weighted sum in expert order
kernel void weighted_sum(device const float *in [[buffer(0)]],
                         device const float *weights [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant MixParams &p [[buffer(3)]],
                         uint at [[thread_position_in_grid]]) {
    if (at >= p.width) {
        return;
    }
    float sum = 0.0f;
    for (uint e = 0; e < p.experts; e++) {
        sum += in[e * p.width + at] * weights[e];
    }
    out[at] = sum;
}
