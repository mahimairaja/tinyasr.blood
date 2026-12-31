// Launchers of the Zipformer2 kernels. Every kernel is encoded on PyTorch's own MPS stream encoder, so it runs in
// order with PyTorch's work and never opens a second encoder on its command buffer.

#include <torch/torch.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <ATen/mps/MPSStream.h>

#include <functional>
#include <map>
#include <mutex>
#include <string>

#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#else
#error "EMBEDDED_METALLIB_HEADER not defined"
#endif

namespace {

id<MTLDevice> device() {
  static id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  return d;
}

id<MTLLibrary> library() {
  static id<MTLLibrary> lib = nil;
  static std::once_flag once;
  std::call_once(once, [] {
    NSError *error = nil;
    lib = EMBEDDED_METALLIB_NAMESPACE::createLibrary(device(), &error);
    TORCH_CHECK(lib, "Failed to create Metal library: ", error.localizedDescription.UTF8String);
  });
  return lib;
}

// The pipeline of kernel `name`; for mm, with the function constants bias, act and add.
id<MTLComputePipelineState> pipeline(const std::string &name, int bias = -1, int act = 0, int add = 0) {
  static std::map<std::string, id<MTLComputePipelineState>> cache;
  static std::mutex mu;
  const std::string key = name + "/" + std::to_string(bias) + "/" + std::to_string(act) + "/" + std::to_string(add);
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  NSError *error = nil;
  id<MTLFunction> fn;
  NSString *fname = [NSString stringWithUTF8String:name.c_str()];
  if (bias >= 0) {
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    uint32_t b = bias, a = act, d = add;
    [cv setConstantValue:&b type:MTLDataTypeUInt atIndex:0];
    [cv setConstantValue:&a type:MTLDataTypeUInt atIndex:1];
    [cv setConstantValue:&d type:MTLDataTypeUInt atIndex:2];
    fn = [library() newFunctionWithName:fname constantValues:cv error:&error];
  } else {
    fn = [library() newFunctionWithName:fname];
  }
  TORCH_CHECK(fn, "Metal function not found: ", name);
  id<MTLComputePipelineState> p = [device() newComputePipelineStateWithFunction:fn error:&error];
  TORCH_CHECK(p, "Failed to build pipeline ", name, ": ", error.localizedDescription.UTF8String);
  cache[key] = p;
  return p;
}

id<MTLBuffer> buf(const torch::Tensor &t) { return __builtin_bit_cast(id<MTLBuffer>, t.storage().data()); }

void bind(id<MTLComputeCommandEncoder> enc, const torch::Tensor &t, NSUInteger index) {
  [enc setBuffer:buf(t) offset:t.storage_offset() * t.element_size() atIndex:index];
}

void encode(const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^() {
    f(stream->commandEncoder());
  });
}

void check(const torch::Tensor &t, const char *name) {
  TORCH_CHECK(t.device().is_mps(), name, " must be an MPS tensor");
  TORCH_CHECK(t.scalar_type() == at::ScalarType::Float, name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// One thread per element, 256 threads a group, uint parameters in buffer 15.
void run1d(const std::string &name, const std::vector<const torch::Tensor *> &ts, std::vector<uint32_t> p, uint64_t n) {
  if (n == 0) return;
  id<MTLComputePipelineState> pso = pipeline(name);
  encode([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:pso];
    for (size_t i = 0; i < ts.size(); i++) bind(enc, *ts[i], i);
    [enc setBytes:p.data() length:p.size() * sizeof(uint32_t) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  });
}

}  // namespace

struct MmP {
  uint32_t n_in, n_out, rows;
};

// out [rows, n_out] = act(x [rows, n_in] W^T + b); act 0 none, 1 swoosh_l, 2 swoosh_r.
void linear(torch::Tensor &out, torch::Tensor const &x, torch::Tensor const &w, c10::optional<torch::Tensor> const &b,
            int64_t act) {
  check(out, "out"); check(x, "x"); check(w, "w");
  const int64_t n_in = w.size(1), n_out = w.size(0), rows = x.numel() / n_in;
  TORCH_CHECK(n_in % 8 == 0, "linear: n_in must be a multiple of 8");
  TORCH_CHECK(out.numel() == rows * n_out, "linear: out has the wrong size");
  if (rows == 0) return;
  const bool has_b = b.has_value();
  if (has_b) check(*b, "b");
  id<MTLComputePipelineState> pso = pipeline("mm", has_b ? 1 : 0, (int)act, 0);
  MmP p{(uint32_t)n_in, (uint32_t)n_out, (uint32_t)rows};
  encode([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:pso];
    bind(enc, w, 0); bind(enc, x, 1); bind(enc, out, 2); bind(enc, has_b ? *b : w, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 63) / 64, (rows + 63) / 64, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  });
}

// out [heads, t, t] = softmax_j(q_i.k_j + pq_i.P[t-1-i+j]); y [t, w] holds q, k, pq; P [2t-1, heads*pd].
void attn_weights(torch::Tensor &out, torch::Tensor const &y, torch::Tensor const &P, int64_t heads, int64_t qd,
                  int64_t pd) {
  check(out, "out"); check(y, "y"); check(P, "P");
  const int64_t t = y.size(0), w = y.size(1);
  TORCH_CHECK(out.numel() == heads * t * t, "attn_weights: out has the wrong size");
  run1d("attn_scores", {&y, &P, &out}, {(uint32_t)t, (uint32_t)heads, (uint32_t)qd, (uint32_t)pd, (uint32_t)w},
        heads * t * t);
  if (heads * t == 0) return;
  id<MTLComputePipelineState> pso = pipeline("softmax_rows");
  uint32_t p = (uint32_t)t;
  encode([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:pso];
    bind(enc, out, 0);
    [enc setBytes:&p length:sizeof(p) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(heads * t, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  });
}

// out [t, heads*d]: per head, weights [t, t] times the head's slice of v (row width vd, from column voff).
void attn_apply(torch::Tensor &out, torch::Tensor const &w, torch::Tensor const &v, int64_t heads, int64_t d,
                int64_t vd, int64_t voff) {
  check(out, "out"); check(w, "w"); check(v, "v");
  const int64_t t = v.size(0);
  run1d("attn_apply", {&w, &v, &out}, {(uint32_t)t, (uint32_t)heads, (uint32_t)d, (uint32_t)vd, (uint32_t)voff},
        t * heads * d);
}

// out [t, hid] = z[:, hid:2hid] * tanh(z[:, :hid]).
void nl_gate(torch::Tensor &out, torch::Tensor const &z, int64_t hid) {
  check(out, "out"); check(z, "z");
  run1d("nl_gate", {&z, &out}, {(uint32_t)out.numel(), (uint32_t)hid}, out.numel());
}

// o [t, hid] *= z[:, 2hid:3hid].
void nl_mul(torch::Tensor &o, torch::Tensor const &z, int64_t hid) {
  check(o, "o"); check(z, "z");
  run1d("nl_mul", {&z, &o}, {(uint32_t)o.numel(), (uint32_t)hid}, o.numel());
}

// out [t, d] = z[:, :d] * sigmoid(z[:, d:]).
void glu(torch::Tensor &out, torch::Tensor const &z, int64_t d) {
  check(out, "out"); check(z, "z");
  run1d("glu", {&z, &out}, {(uint32_t)out.numel(), (uint32_t)d}, out.numel());
}

// The conv module's depthwise part (causal + chunkwise with edge scales), then swoosh_r. g [t, d].
void conv_dw(torch::Tensor &out, torch::Tensor const &g, torch::Tensor const &causal_w, torch::Tensor const &causal_b,
             torch::Tensor const &chunk_w, torch::Tensor const &chunk_b, torch::Tensor const &scale, int64_t kernel) {
  check(out, "out"); check(g, "g");
  check(causal_w, "causal_w"); check(causal_b, "causal_b"); check(chunk_w, "chunk_w"); check(chunk_b, "chunk_b");
  check(scale, "scale");
  const int64_t t = g.size(0), d = g.size(1);
  run1d("conv_dw", {&g, &causal_w, &causal_b, &chunk_w, &chunk_b, &scale, &out},
        {(uint32_t)t, (uint32_t)d, (uint32_t)kernel}, t * d);
}

// x [rows, d] = x * exp(log_scale) / rms(x - bias), in place.
void bias_norm(torch::Tensor &x, torch::Tensor const &bias, torch::Tensor const &log_scale) {
  check(x, "x"); check(bias, "bias"); check(log_scale, "log_scale");
  const int64_t d = bias.numel(), rows = x.numel() / d;
  if (rows == 0) return;
  id<MTLComputePipelineState> pso = pipeline("bias_norm");
  uint32_t p[2] = {(uint32_t)rows, (uint32_t)d};
  encode([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:pso];
    bind(enc, x, 0); bind(enc, bias, 1); bind(enc, log_scale, 2);
    [enc setBytes:p length:sizeof(p) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  });
}
