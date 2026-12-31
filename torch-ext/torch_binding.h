#pragma once

#include <torch/torch.h>

void linear(torch::Tensor &out, torch::Tensor const &x, torch::Tensor const &w, c10::optional<torch::Tensor> const &b,
            int64_t act);
void attn_weights(torch::Tensor &out, torch::Tensor const &y, torch::Tensor const &P, int64_t heads, int64_t qd,
                  int64_t pd);
void attn_apply(torch::Tensor &out, torch::Tensor const &w, torch::Tensor const &v, int64_t heads, int64_t d,
                int64_t vd, int64_t voff);
void nl_gate(torch::Tensor &out, torch::Tensor const &z, int64_t hid);
void nl_mul(torch::Tensor &o, torch::Tensor const &z, int64_t hid);
void glu(torch::Tensor &out, torch::Tensor const &z, int64_t d);
void conv_dw(torch::Tensor &out, torch::Tensor const &g, torch::Tensor const &causal_w, torch::Tensor const &causal_b,
             torch::Tensor const &chunk_w, torch::Tensor const &chunk_b, torch::Tensor const &scale, int64_t kernel);
void bias_norm(torch::Tensor &x, torch::Tensor const &bias, torch::Tensor const &log_scale);
