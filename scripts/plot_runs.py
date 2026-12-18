from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import pandas as pd
import matplotlib.pyplot as plt

def load_run(run_dir):
    ea = EventAccumulator(run_dir)
    ea.Reload()
    events = ea.Scalars("valid/loss")
    steps = [event.step for event in events]
    losses = [event.value for event in events]
    df = pd.DataFrame({"step": steps, "loss": losses})
    return df

lrs = ["1e-4", "3e-4", "6e-4", "1e-3", "1.7e-3", "3e-3", "1e-2", "3e-2", "1e-1"]

batch_runs = {
    "bs_1": 1,
    "bs_8": 8,
    "lr_1e-3": 32,   # the batch-32 run from the LR sweep
    "bs_64": 64,
    "bs_128": 128,
}

runs = {
    "test_40000": "LR 3e-4",
    "lr_1e-3_40k": "LR 1e-3",
}
norm_runs = {
    "lr_1e-3": "Pre-norm (baseline)",
    # "norm_none_3e-3": "No norm (3e-3)",
    "norm_none": "No norm (1e-3)",
    "nope": "No RoPE (1e-3)"
}

swiglu_silu_runs = {
    "lr_1e-3": "SwiGLU (baseline)",
    "silu_5k": "SiLU (no SwiGLU)"
}

comparison_40k = {
    "lr_1e-3_40k": "TinyStories 40k",
    "owt_40k": "OWT 40k"
}

for folder, label in comparison_40k.items():
    df = load_run(f"./runs/{folder}")
    plt.plot(df["step"], df["loss"], label=label)
plt.xlabel("Step")
plt.ylabel("Loss")
plt.legend()
#plt.ylim(1.5, 3.5)
plt.savefig("./assets/40k_comp")



# for lr in lrs:
#     df = load_run(f"./runs/lr_{lr}")
#     print(lr,df["loss"].iloc[-1])
#     plt.plot(df["step"], df["loss"].rolling(3).mean(), label=f"LR: {lr}")
# plt.xlabel("Step")
# plt.ylabel("Loss")
# plt.legend()
#plt.ylim(1.5, 3.0)
#plt.savefig("./assets/valid_loss_curve_lr_full.png")

# plt.figure()
# for folder, label in runs.items():
#     df = load_run(f"./runs/{folder}")
#     plt.plot(df["step"], df["loss"].rolling(3).mean(), label=label)
# plt.xlabel("Step")
# plt.ylabel("Loss")
# plt.legend()
# plt.ylim(1.3, 2.0)
# plt.savefig("./assets/40k_runs_comparison.png")