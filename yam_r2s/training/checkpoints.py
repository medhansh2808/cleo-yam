import json


def load(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def save(path, data):
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
