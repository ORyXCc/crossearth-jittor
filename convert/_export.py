"""Run in the PyTorch environment. Write plain tensors readable by jt.load."""
import sys
import torch


def export(source, output):
    original = torch.load(source, map_location="cpu", weights_only=True)
    save_plain_tensors(original, output)


def save_plain_tensors(original, output, *, metadata=None):
    state = {k: torch.from_numpy(v.detach().cpu().contiguous().numpy()) for k,v in original.items()}
    torch.save(state if metadata is None else {**metadata, "state_dict": state}, output)
    restored = torch.load(output, map_location="cpu", weights_only=True)
    if metadata is not None:
        tensors = restored.pop("state_dict")
        if restored != metadata:
            raise ValueError("PTH metadata round-trip mismatch")
        restored = tensors
    if restored.keys() != original.keys() or any(
        restored[k].dtype != v.dtype or not torch.equal(restored[k], v) for k,v in original.items()
    ):
        raise ValueError("PTH round-trip mismatch")


if __name__ == "__main__":
    export(*sys.argv[1:])
