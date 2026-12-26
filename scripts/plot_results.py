"""График обучения и конечные расстояния по эпизодам."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def plot(curves, distances, path):
    ink, gray = "#182937", "#516678"
    colors = ["#245cb9", "#a0610b", "#008477", "#c63b39", "#7954b6"]
    fig = plt.figure(figsize=(11, 7.6), dpi=160)
    fig.text(.045, .94, "Средняя награда за эпизод при обучении", size=17, weight="bold", color=ink)
    ax = fig.add_axes([.09, .54, .85, .355])
    ax.set(xlim=(0, 1000), ylim=(0, 4850), yticks=range(0, 4800, 1000))
    ax.set_xticks(range(0, 1001, 100))
    ax.tick_params(length=0, pad=8, labelcolor=gray)
    ax.grid(axis="y", color="#dbe4ea")
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Итерация", color=gray, labelpad=6)
    for (name, curve), color in zip(curves.items(), colors):
        values = [float("nan") if x is None else x for x in curve.values()]
        ax.plot(list(curve), values, color=color, lw=1.2, alpha=.92)
        ax.scatter(max(curve), values[-1], color=color, s=22, clip_on=False, zorder=4)
    fig.text(.045, .394, "Расстояние от куба до цели в конце эпизода, мм",
             size=16, weight="bold", color=ink)
    fig.text(.045, .351, "Успех при расстоянии меньше 50 мм. Цвет линии на графике указан слева от названия.",
             size=10.5, color=gray)
    grid = fig.add_axes([.045, .045, .91, .28])
    grid.axis("off")
    grid.set(xlim=(-4.4, 11.6), ylim=(5, -1))
    for j, label in enumerate(["Запуск"] + [str(i) for i in range(1, 11)] + ["SR"]):
        grid.text(-4.4 if j == 0 else j - .5 + .32 * (j == 11), -.48, label,
                  color=gray, ha="left" if j == 0 else "center", va="center", weight="bold")
    for i, ((name, ds), color) in enumerate(zip(distances.items(), colors)):
        grid.plot([-4.4, -4.02], [i+.5]*2, color=color, lw=3, solid_capstyle="round", clip_on=False)
        grid.text(-3.85, i+.5, name, color=ink, va="center", size=10.8)
        for j, d in enumerate(ds):
            bg, fg = ("#e5f4f0", "#11574e") if d < .05 else ("#fbe3db", "#9d291a")
            grid.add_patch(Rectangle((j+.025, i+.045), .95, .91, color=bg, lw=0))
            grid.text(j+.5, i+.5, str(round(d*1000)), ha="center", va="center", color=fg)
        grid.text(10.82, i+.5, f"{sum(d < .05 for d in ds)}/10",
                  ha="center", va="center", color=ink, weight="bold", size=11)
    fig.savefig(path)
    plt.close(fig)
