#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("linear(Tensor! out, Tensor x, Tensor w, Tensor? b, int act) -> ()");
  ops.def("attn_weights(Tensor! out, Tensor y, Tensor P, int heads, int qd, int pd) -> ()");
  ops.def("attn_apply(Tensor! out, Tensor w, Tensor v, int heads, int d, int vd, int voff) -> ()");
  ops.def("nl_gate(Tensor! out, Tensor z, int hid) -> ()");
  ops.def("nl_mul(Tensor! o, Tensor z, int hid) -> ()");
  ops.def("glu(Tensor! out, Tensor z, int d) -> ()");
  ops.def("conv_dw(Tensor! out, Tensor g, Tensor causal_w, Tensor causal_b, Tensor chunk_w, Tensor chunk_b, "
          "Tensor scale, int kernel) -> ()");
  ops.def("bias_norm(Tensor! x, Tensor bias, Tensor log_scale) -> ()");
#if defined(METAL_KERNEL)
  ops.impl("linear", torch::kMPS, &linear);
  ops.impl("attn_weights", torch::kMPS, &attn_weights);
  ops.impl("attn_apply", torch::kMPS, &attn_apply);
  ops.impl("nl_gate", torch::kMPS, &nl_gate);
  ops.impl("nl_mul", torch::kMPS, &nl_mul);
  ops.impl("glu", torch::kMPS, &glu);
  ops.impl("conv_dw", torch::kMPS, &conv_dw);
  ops.impl("bias_norm", torch::kMPS, &bias_norm);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
