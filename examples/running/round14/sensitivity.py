"""Secondary clearance and outcome diagnostics. Primary collision tolerance stays at .005."""

import numpy as np
from .analysis import series, save, LAYOUT, SETS, selected


def build():
    star = selected()
    rows = []
    for sp in SETS:
        for layout in LAYOUT:
            for gap in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05):
                ref = series("HC1", sp, layout, "gap", "off")
                for name in (star, "HC1", "prefix", "FF1", "GRU1"):
                    g = series(name, sp, layout, "gap")
                    arrived = series(name, sp, layout, "complete")
                    x = ref <= gap
                    y = g <= gap
                    rows.append(
                        dict(
                            split=sp,
                            layout=layout,
                            group=name,
                            margin=gap,
                            n=g.size,
                            below=int(y.sum()),
                            below_pct=y.mean() * 100,
                            completed_above=int((arrived & ~y).sum()),
                            below_to_above=int((x & ~y).sum()),
                            above_to_below=int((~x & y).sum()),
                            median_gap=np.median(g),
                            p05_gap=np.quantile(g, 0.05),
                        )
                    )
    save("sensitivity", rows)
    effects = []
    for sp in SETS:
        for layout in LAYOUT:
            off = series("HC1", sp, layout, "outcome", "off")
            on = series("HC1", sp, layout, "outcome")
            first_off = series("HC1", sp, layout, "first", "off")
            first_on = series("HC1", sp, layout, "first")
            gapoff = series("HC1", sp, layout, "gap", "off")
            gapon = series("HC1", sp, layout, "gap")
            for status, mask, bad in [
                ("saved", (off == 1) & (on == 0), first_off),
                ("lost", (off == 0) & (on == 1), first_on),
            ]:
                d = (gapon - gapoff)[mask]
                if not len(d):
                    continue
                effects.append(
                    dict(
                        split=sp,
                        layout=layout,
                        status=status,
                        n=len(d),
                        peer=bad[mask, 0].sum(),
                        fixed=bad[mask, 1].sum(),
                        dynamic=bad[mask, 2].sum(),
                        median_abs_gap_shift=np.median(np.abs(d)),
                        less_than_01=(np.abs(d) < 0.01).sum(),
                        physical_overlap=(np.minimum(gapoff, gapon)[mask] <= 0).sum(),
                    )
                )
    save("switches", effects)


if __name__ == "__main__":
    build()
