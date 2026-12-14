# Federated simulation notes

`run_federated.py` is a Flower FedAvg simulation using a compact CNN. It partitions a local ImageFolder dataset into synthetic clients and transmits model parameters, not image files.

This is a development scaffold, not a production federation:
- Client partitions are simulated on one machine.
- There is no secure aggregation or differential privacy.
- It does not model institutional governance, network failures, or regulatory controls.
- For real research, use site-held datasets and subject-level partitions.

The script uses Flower's NumPyClient interface and is pinned separately in `requirements-federated.txt`. Flower's newer Message API is documented at https://flower.ai/docs/framework/tutorial-quickstart-pytorch.html.
