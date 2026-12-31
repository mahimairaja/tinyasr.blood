// Zipformer2 encoder kernels of TinyASR, from tinyasr.blood (kernels.metal). All FP32.
// Every kernel but mm is 1-D: one thread per output element, 256 threads per group, bounds-checked. Uint parameters
// come through buffer(15).
#include <metal_stdlib>
using namespace metal;
// kernel-builder compiles with fast math, where tanh is NaN above about 44 and exp, log lose accuracy. The engine's
// kernels expect IEEE results, so the copies below call the precise versions.
#define tanh(x) precise::tanh(x)
#define exp(x) precise::exp(x)
#define log(x) precise::log(x)
#define rsqrt(x) precise::rsqrt(x)

constant uint FC_BIAS [[function_constant(0)]];  // 1: add bias at the store
constant uint FC_ACT  [[function_constant(1)]];  // 0 none, 1 swoosh_l, 2 swoosh_r
constant uint FC_ADD  [[function_constant(2)]];  // 1: y += result (residual add)
constant uint FC_BT   [[function_constant(3)]];  // bmm: 1 = B is [N][K] (Y = A B^T), 0 = B is [K][N] (Y = A B)
constant uint FC_POS  [[function_constant(4)]];
constant uint FC_HALF [[function_constant(5)]];  // mm: 1 = fp16 operands in threadgroup memory, fp32 accumulate  // bmm: 1 = add the relative-position term of attn_scores

static inline float softplus(float x) { return max(x, 0.0f) + log(1.0f + exp(-fabs(x))); }
static inline float swoosh_l(float x) { return softplus(x - 4.0f) - 0.08f * x - 0.035f; }
static inline float swoosh_r(float x) { return softplus(x - 1.0f) - 0.08f * x - 0.3132617f; }
static inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// ---------------------------------------------------------------------------------------------
// Y [rows, n_out] (=|+=) act(X [rows, n_in] * W^T + b). W row-major [n_out][n_in] (PyTorch).
// 64x64 output tiles, K step 32, 256 threads in 8 simdgroups (after whisper.blood / llama.blood
// mm_enc, MIT). n_in must be a multiple of 8; the K tail is zero-filled.
constant uint TR = 64, TO = 64, TK = 32, KS = 36, OS = 68;
struct MmP { uint n_in, n_out, rows; };

kernel void mm(const device float *w [[buffer(0)]], const device float *x [[buffer(1)]],
               device float *y [[buffer(2)]], const device float *bias [[buffer(3)]],
               constant MmP &p [[buffer(15)]],
               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct { float xs[TR * KS]; float ws[TK * OS]; } k;
        float out[TR * TO];
    } sm;
    const uint o0 = tg.x * TO, r0 = tg.y * TR;
    const uint wo = tid / 4, part = tid & 3;
    const bool w_ok = o0 + wo < p.n_out;
    const device float *wrow = w + ulong(w_ok ? o0 + wo : 0u) * p.n_in;
    const uint sr = 16 * (sg / 2), so = 32 * (sg & 1);
    simdgroup_float8x8 acc[2][4];
    for (uint a = 0; a < 2; a++) for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint xe0 = tid, xe1 = tid + 256;
    const uint xr0 = xe0 / (TK / 4), xc0 = (xe0 % (TK / 4)) * 4;
    const uint xr1 = xe1 / (TK / 4), xc1 = (xe1 % (TK / 4)) * 4;
    const bool x0_ok = r0 + xr0 < p.rows, x1_ok = r0 + xr1 < p.rows;
    const device float *x0 = x + ulong(x0_ok ? r0 + xr0 : 0u) * p.n_in + xc0;
    const device float *x1 = x + ulong(x1_ok ? r0 + xr1 : 0u) * p.n_in + xc1;
    for (uint k = 0; k < p.n_in; k += TK) {
        float4 a0 = (x0_ok && k + xc0 < p.n_in) ? float4(*(const device packed_float4 *)(x0 + k)) : float4(0.0f);
        float4 a1 = (x1_ok && k + xc1 < p.n_in) ? float4(*(const device packed_float4 *)(x1 + k)) : float4(0.0f);
        float4 wa = 0.0f, wb = 0.0f;
        if (w_ok && k + 8 * part < p.n_in) {
            const device packed_float4 *q = (const device packed_float4 *)(wrow + k + 8 * part);
            wa = float4(q[0]); wb = float4(q[1]);
        }
        *(threadgroup float4 *)(sm.k.xs + xr0 * KS + xc0) = a0;
        *(threadgroup float4 *)(sm.k.xs + xr1 * KS + xc1) = a1;
        threadgroup float *wc = sm.k.ws + wo;
        const uint j0 = 8 * part;
        wc[(j0 + 0) * OS] = wa.x; wc[(j0 + 1) * OS] = wa.y; wc[(j0 + 2) * OS] = wa.z; wc[(j0 + 3) * OS] = wa.w;
        wc[(j0 + 4) * OS] = wb.x; wc[(j0 + 5) * OS] = wb.y; wc[(j0 + 6) * OS] = wb.z; wc[(j0 + 7) * OS] = wb.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 xa[2], wt[4];
            for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], sm.k.xs + (sr + 8 * a) * KS + kk, KS);
            for (uint c = 0; c < 4; c++) simdgroup_load(wt[c], sm.k.ws + kk * OS + so + 8 * c, OS);
            for (uint a = 0; a < 2; a++) for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wt[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint a = 0; a < 2; a++) for (uint c = 0; c < 4; c++)
        simdgroup_store(acc[a][c], sm.out + (sr + 8 * a) * TO + so + 8 * c, TO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < TR * TO; e += 256) {
        const uint r = e / TO, c = e % TO;
        if (r0 + r < p.rows && o0 + c < p.n_out) {
            float v = sm.out[e];
            if (FC_BIAS) v += bias[o0 + c];
            if (FC_ACT == 1) v = swoosh_l(v);
            if (FC_ACT == 2) v = swoosh_r(v);
            const ulong at = ulong(r0 + r) * p.n_out + o0 + c;
            if (FC_ADD) y[at] += v; else y[at] = v;
        }
    }
}


// ---------------------------------------------------------------------------------------------
// Attention scores s[h][i][j] = q_i.k_j + pq_i.P[t-1-i+j] (full context). p: t, heads, qd, pd, w (row width of y).
kernel void attn_scores(const device float *y [[buffer(0)]], const device float *P [[buffer(1)]],
                        device float *s [[buffer(2)]], constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    const uint t = p[0], H = p[1], qd = p[2], pd = p[3], w = p[4];
    if (g >= H * t * t) return;
    const uint j = g % t, i = (g / t) % t, h = g / (t * t);
    const device float *q = y + ulong(i) * w + h * qd;
    const device float *k = y + ulong(j) * w + H * qd + h * qd;
    float a = 0.0f;
    for (uint c = 0; c < qd; c++) a += q[c] * k[c];
    const device float *pq = y + ulong(i) * w + 2 * H * qd + h * pd;
    const device float *pr = P + ulong(t - 1 - i + j) * (H * pd) + h * pd;
    for (uint c = 0; c < pd; c++) a += pq[c] * pr[c];
    s[g] = a;
}

// Softmax of each row of length p[0]; one 256-thread group per row.
kernel void softmax_rows(device float *s [[buffer(0)]], constant uint *p [[buffer(15)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float red[32];
    const uint t = p[0];
    device float *r = s + ulong(row) * t;
    float m = -1e30f;
    for (uint j = tid; j < t; j += 256) m = max(m, r[j]);
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (uint q = 1; q < nsg; q++) m = max(m, red[q]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z = 0.0f;
    for (uint j = tid; j < t; j += 256) { const float e = exp(r[j] - m); r[j] = e; z += e; }
    z = simd_sum(z);
    if (lane == 0) red[sg] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    z = 0.0f;
    for (uint q = 0; q < nsg; q++) z += red[q];
    const float inv = 1.0f / z;
    for (uint j = tid; j < t; j += 256) r[j] *= inv;
}

// out[i][h*d + c] = sum_j w[h][i][j] v[j*vd + voff + h*d + c]. p: t, heads, d, vd, voff.
kernel void attn_apply(const device float *wt [[buffer(0)]], const device float *v [[buffer(1)]],
                       device float *o [[buffer(2)]], constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    const uint t = p[0], H = p[1], d = p[2], vd = p[3], voff = p[4];
    if (g >= t * H * d) return;
    const uint c = g % d, h = (g / d) % H, i = g / (d * H);
    const device float *wr = wt + (ulong(h) * t + i) * t;
    const device float *vc = v + voff + h * d + c;
    float a = 0.0f;
    for (uint j = 0; j < t; j++) a += wr[j] * vc[ulong(j) * vd];
    o[g] = a;
}

// NonlinAttention gate: xs[i][c] = z[i][hid+c] * tanh(z[i][c]). p: n = t*hid, hid.
kernel void nl_gate(const device float *z [[buffer(0)]], device float *xs [[buffer(1)]],
                    constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    if (g >= p[0]) return;
    const uint hid = p[1], c = g % hid, i = g / hid;
    const device float *zr = z + ulong(i) * 3 * hid;
    xs[g] = zr[hid + c] * tanh(zr[c]);
}

// o[i][c] *= z[i][2hid+c]. p: n, hid.
kernel void nl_mul(const device float *z [[buffer(0)]], device float *o [[buffer(1)]],
                   constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    if (g >= p[0]) return;
    const uint hid = p[1], c = g % hid, i = g / hid;
    o[g] *= z[ulong(i) * 3 * hid + 2 * hid + c];
}

// g[i][c] = z[i][c] * sigmoid(z[i][d+c]). p: n = t*d, d.
kernel void glu(const device float *z [[buffer(0)]], device float *o [[buffer(1)]],
                constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    if (g >= p[0]) return;
    const uint d = p[1], c = g % d, i = g / d;
    o[g] = z[ulong(i) * 2 * d + c] * sigm(z[ulong(i) * 2 * d + d + c]);
}

// Conv module depthwise part (causal + chunkwise with edge scales), then swoosh_r. p: t, d, k.
kernel void conv_dw(const device float *gin [[buffer(0)]], const device float *cw [[buffer(1)]],
                    const device float *cb [[buffer(2)]], const device float *kw [[buffer(3)]],
                    const device float *kb [[buffer(4)]], const device float *sc [[buffer(5)]],
                    device float *yo [[buffer(6)]], constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    const uint t = p[0], d = p[1], k = p[2];
    if (g >= t * d) return;
    const uint c = g % d, i = g / d, lp = k / 2, half_ = lp + 1;
    float a = cb[c];
    for (uint u = 0; u < half_; u++)
        if (i + u >= lp) a += cw[c * half_ + u] * gin[ulong(i + u - lp) * d + c];
    float b = kb[c];
    for (uint u = 0; u < k; u++)
        if (i + u >= lp && i + u - lp < t) b += kw[c * k + u] * gin[ulong(i + u - lp) * d + c];
    const bool has_l = t < k ? true : i < k;
    const bool has_r = t < k ? true : i >= t - k;
    const uint li = i;
    const uint ri = t < k ? k - t + i : (i >= t - k ? i - (t - k) : 0u);
    float s = 1.0f;
    if (has_l) s += sc[c * k + li];
    if (has_r) s += sc[d * k + c * k + ri];
    yo[g] = swoosh_r(a + b * s);
}


// BiasNorm per row: x * exp(log_scale) / rms(x - bias). One 32-thread simdgroup per row. p: rows, d.
kernel void bias_norm(device float *x [[buffer(0)]], const device float *bias [[buffer(1)]],
                      const device float *log_scale [[buffer(2)]],
                      constant uint *p [[buffer(15)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    const uint d = p[1];
    const float scale = exp(log_scale[0]);
    device float *r = x + ulong(row) * d;
    float ms = 0.0f;
    for (uint c = lane; c < d; c += 32) { const float v = r[c] - bias[c]; ms += v * v; }
    ms = simd_sum(ms);
    const float s = scale * rsqrt(ms / float(d));
    for (uint c = lane; c < d; c += 32) r[c] = r[c] * s;
}
