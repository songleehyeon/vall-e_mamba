"""Compare the Transformer and Mamba backbones on parameter count,
forward/backward latency, peak GPU memory and AR decoding speed.

Uses randomly initialised models and random tokens, so it measures the
*cost* of each backbone, not its quality.

    python -m scripts.benchmark --model ar-quarter --lengths 250 500 1000 2000
"""

import argparse
import sys
import time

import torch

# vall_e.config parses sys.argv on import; keep it away from our flags.
_argv, sys.argv = sys.argv, sys.argv[:1]
from vall_e.vall_e.ar import AR  # noqa: E402
from vall_e.vall_e.nar import NAR  # noqa: E402

sys.argv = _argv

PRESETS = {
    "quarter": dict(d_model=256, n_heads=4, n_layers=12),
    "half": dict(d_model=512, n_heads=8, n_layers=12),
    "full": dict(d_model=1024, n_heads=16, n_layers=12),
}
N_TOKENS = 1024


def build(kind, size, backbone, device):
    Model = AR if kind == "ar" else NAR
    return Model(N_TOKENS, backbone=backbone, **PRESETS[size]).to(device)


def make_batch(kind, batch, n_text, n_prom, n_resp, device):
    text = [torch.randint(0, 100, (n_text,), device=device) for _ in range(batch)]
    proms = [torch.randint(0, N_TOKENS, (n_prom, 8), device=device) for _ in range(batch)]
    if kind == "ar":
        resp = [torch.randint(0, N_TOKENS, (n_resp,), device=device) for _ in range(batch)]
        return dict(text_list=text, proms_list=proms, resp_list=resp)
    resps = [torch.randint(0, N_TOKENS, (n_resp, 8), device=device) for _ in range(batch)]
    return dict(text_list=text, proms_list=proms, resps_list=resps)


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def train_step_cost(model, batch, device, n_iters):
    """Mean seconds and peak memory (MiB) of one forward + backward pass."""
    model.train()

    def step():
        model.zero_grad(set_to_none=True)
        model(**batch)
        sum(model.loss.values()).backward()

    for _ in range(3):  # warm-up
        step()
    sync(device)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        step()
    sync(device)
    dt = (time.perf_counter() - t0) / n_iters
    return dt, torch.cuda.max_memory_allocated() / 2**20


@torch.inference_mode()
def ar_decode_speed(model, batch, device, steps):
    """Tokens/s of naive AR sampling (the whole prefix is re-encoded every step)."""
    model.eval()
    kwargs = dict(text_list=batch["text_list"], proms_list=batch["proms_list"])
    # Sampling may hit the stop token early; count what was actually generated.
    sync(device)
    t0 = time.perf_counter()
    out = model(**kwargs, max_steps=steps, sampling_temperature=1.0)
    sync(device)
    dt = time.perf_counter() - t0
    return max(len(o) for o in out) / dt, max(len(o) for o in out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ar-quarter", help="{ar,nar}-{quarter,half,full}")
    parser.add_argument("--lengths", type=int, nargs="+", default=[250, 500, 1000, 2000],
                        help="response lengths in codec frames (75 frames = 1 s)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-text", type=int, default=50)
    parser.add_argument("--n-prom", type=int, default=225)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--decode-steps", type=int, default=0,
                        help="if > 0 (AR only), also time AR sampling for this many steps")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    kind, size = args.model.split("-")
    torch.manual_seed(0)

    print(f"model={args.model} batch={args.batch_size} text={args.n_text} prom={args.n_prom}")
    print(f"gpu={torch.cuda.get_device_name()} torch={torch.__version__}\n")
    print("| backbone | params (M) | resp frames | train step (ms) | peak mem (MiB) |")
    print("|---|---:|---:|---:|---:|")
    for backbone in ["transformer", "mamba"]:
        model = build(kind, size, backbone, args.device)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        for n in args.lengths:
            batch = make_batch(kind, args.batch_size, args.n_text, args.n_prom, n, args.device)
            try:
                dt, mem = train_step_cost(model, batch, args.device, args.iters)
                print(f"| {backbone} | {n_params:.2f} | {n} | {dt * 1e3:.1f} | {mem:.0f} |")
            except torch.cuda.OutOfMemoryError:
                print(f"| {backbone} | {n_params:.2f} | {n} | OOM | OOM |")
                torch.cuda.empty_cache()
        if kind == "ar" and args.decode_steps > 0:
            batch = make_batch(kind, 1, args.n_text, args.n_prom, 1, args.device)
            tps, n_gen = ar_decode_speed(model, batch, args.device, args.decode_steps)
            print(f"<!-- {backbone}: AR decoding {tps:.1f} tokens/s over {n_gen} steps (batch 1) -->")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
