import argparse, torch, torch.optim as optim
from .model import TinyDecoderLM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--model-dim", type=int, default=768)
    ap.add_argument("--vocab", type=int, default=32000)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyDecoderLM(vocab_size=args.vocab, dim=args.model_dim).to(device)
    opt = optim.AdamW(model.parameters(), lr=3e-4)

    for step in range(args.steps):
        x = torch.randint(0, args.vocab, (2, args.seq_len), device=device)
        y = model(x)
        loss = torch.nn.functional.cross_entropy(y[:, :-1, :].reshape(-1, args.vocab), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1 == 0:
            print(f"step {step} loss {loss.item():.4f}")
    os.makedirs("out", exist_ok=True)
    torch.save(model.state_dict(), "out/torch_ckpt.pt")

if __name__ == "__main__":
    import os
    main()
