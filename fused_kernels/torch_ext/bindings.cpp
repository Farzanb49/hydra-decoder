#include <torch/extension.h>

torch::Tensor fused_attn_rope(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                              int64_t causal, double dropout_p) {
  auto out = torch::empty_like(q);
  // NOTE: This is a CPU fallback stub for now.
  // Replace by launching CUDA kernel via ATen CUDA dispatch.
  out.copy_(q);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_attn_rope", &fused_attn_rope, "Fused Attn+RoPE (stub)");
}
