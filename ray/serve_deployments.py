from ray import serve
from fastapi import FastAPI, Request
from inference.workers.torch_worker import TorchWorker
from inference.workers.jax_worker import JaxWorker

app = FastAPI()

@app.get("/healthz")
async def healthz():
    return {"ok": True}

@serve.deployment
@serve.ingress(app)
class Entry:
    def __init__(self, torch_ref, jax_ref):
        self.torch = torch_ref
        self.jax = jax_ref

    @app.post("/generate/torch")
    async def gen_torch(self, request: Request):
        data = await request.json()
        return await self.torch.__call__.remote(data)  # type: ignore

    @app.post("/generate/jax")
    async def gen_jax(self, request: Request):
        data = await request.json()
        return await self.jax.__call__.remote(data)  # type: ignore

if __name__ == "__main__":
    serve.start()
    TorchWorker.deploy()
    JaxWorker.deploy()
    Entry.deploy(TorchWorker.bind(), JaxWorker.bind())
    print("Ray Serve running.")
