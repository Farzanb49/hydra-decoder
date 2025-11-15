import argparse, torch, numpy as np, os
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch-ckpt", required=True)
    ap.add_argument("--jax-ckpt", required=True)
    args = ap.parse_args()
    sd = torch.load(args.torch_ckpt, map_location="cpu")
    arrays = {k.replace(".", "_"): v.numpy() for k,v in sd.items() if v.is_floating_point()}
    os.makedirs(os.path.dirname(args.jax_ckpt), exist_ok=True)
    np.savez(args.jax_ckpt, **arrays)
    print("wrote", args.jax_ckpt)

if __name__ == "__main__":
    main()
