# Hydra-Serve (Starter Scaffold)

Dual-stack LLM training & inference with shared fused kernels.

**Stacks**
- Training: PyTorch + JAX/XLA (weight parity).
- Serving: Ray Serve workers (Torch & JAX) behind a Rust gRPC gateway.
- Kernels: Single C++/CUDA fused attention+RoPE, bound into Torch & JAX.
- Observability: Prometheus metrics in Rust; room for Grafana dashboards.
- Deploy: Dockerfiles & Helm chart skeleton.

## Quickstart

### 0) Prereqs
- Python 3.10+, CUDA toolkit, PyTorch+CUDA, JAX+CUDA, Ray >= 2.9, protoc.
- Rust stable (nightly not required), cargo, protoc.
- (Optional) Kubernetes + Helm for cluster deploy.

### 1) Create & activate venv, install deps
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Build Torch fused kernel extension
```bash
cd fused_kernels/torch_ext
python setup.py build_ext --inplace
cd ../..
```

### 3) Sanity-run Torch training
```bash
python training/torch/train.py --steps 10 --seq-len 256 --model-dim 768
```

### 4) JAX parity check
```bash
python training/jax/train.py --steps 5 --seq-len 256 --model-dim 768
python training/convert/torch_to_jax.py --torch-ckpt out/torch_ckpt.pt --jax-ckpt out/jax_ckpt.npz
python tests/correctness/parity_test.py
```

### 5) Start Ray Serve workers
```bash
ray start --head
python ray/serve_deployments.py
```

### 6) Run Rust gateway
```bash
cd gateway/rust
cargo run
```

Then send streaming requests to the gateway (see `gateway/proto/service.proto`).

## Layout
See comments within each directory for next steps and TODOs.
