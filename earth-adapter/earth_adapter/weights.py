def check_state(model, state):
    check_tensors(model.state_dict(), state)


def check_tensors(expected, state):
    missing = sorted(expected.keys() - state.keys())
    extra = sorted(state.keys() - expected.keys())
    if missing or extra:
        raise ValueError(f"Missing keys: {missing}; unexpected keys: {extra}")
    for name, target in expected.items():
        value = state[name]
        if tuple(value.shape) != tuple(target.shape) or str(value.dtype) != str(target.dtype):
            raise ValueError(f"{name}: expected {target.shape} {target.dtype}, got {value.shape} {value.dtype}")

