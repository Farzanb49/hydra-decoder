from ray import serve
import torch
from training.torch.model import TinyDecoderLM

@serve.deployment(route_prefix="/torch")
class TorchWorker:
    def __init__(self, vocab=32000, dim=768):
        self.model = TinyDecoderLM(vocab, dim).eval().to("cuda" if torch.cuda.is_available() else "cpu")

    async def __call__(self, request):
        data = await request.json()
        # Expect {'tokens': [ .. ]}
        import numpy as np
        x = torch.tensor(data.get("tokens", [1,2,3]), dtype=torch.long, device=self.model.lm.weight.device).unsqueeze(0)
        with torch.no_grad():
            y = self.model(x)[:,-1,:].softmax(-1).squeeze(0)
        top = torch.topk(y, k=5)
        return {"top_indices": top.indices.tolist(), "top_probs": top.values.tolist()}
