# Minimal placeholder for a batching scheduler. Flesh out for real-time decoding.
class Batcher:
    def __init__(self, max_batch_tokens=4096):
        self.max_batch_tokens = max_batch_tokens
        self.queue = []
    def submit(self, req):
        self.queue.append(req)
    def next_batch(self):
        if not self.queue: return []
        batch = [self.queue.pop(0)]
        return batch
