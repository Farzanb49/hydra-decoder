# Placeholder for Ray Tune sweeps over latency/throughput knobs.
from ray import tune
def trainable(config):
    # TODO: plug into gateway or worker and measure latency.
    return {"latency_ms": 1000.0/config["batch"]}
if __name__ == "__main__":
    tune.run(trainable, config={"batch": tune.grid_search([1,2,4,8,16])})
