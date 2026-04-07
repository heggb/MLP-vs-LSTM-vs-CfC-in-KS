import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"


def draw_window_scheme(window=12, strides=(1, 2, 4, 8), dt_solver=0.01, out="window_scheme.png"):
    fig, axes = plt.subplots(len(strides), 1, figsize=(8, 1.8 * len(strides)), sharex=False)
    if len(strides) == 1:
        axes = [axes]
    for ax, stride in zip(axes, strides):
        times = [-(window - 1 - i) * stride * dt_solver for i in range(window)]
        ax.hlines(0, min(times), 0, linewidth=1.5)
        ax.scatter(times, [0] * len(times), s=45, zorder=3)
        for t in times:
            ax.vlines(t, -0.03, 0.03, linewidth=1)
        ax.set_title(f"window={window}, stride={stride}, Δt_obs={stride * dt_solver:.2f}")
        ax.set_yticks([])
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("время относительно текущего момента")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


if __name__ == "__main__":
    draw_window_scheme()
