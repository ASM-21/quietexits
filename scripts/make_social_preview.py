#!/usr/bin/env python3
"""Generate the GitHub social preview card (1280x640).

This is the image that renders when the repository is pasted into Slack, X or
Hacker News. It shares a palette with the landing page in docs/index.html: cool
paper rather than the warm cream that every generated design uses, oxblood
reserved exclusively for struck claims, slate blue reserved for measured
quantities.

The card states the five claims the way they are usually stated and then strikes
four of them. The fifth is left standing under a dotted rule, because "we could
not test this" is a different verdict from "this is not supported" and collapsing
the two would overstate the result.

Run after any headline number changes: python scripts/make_social_preview.py
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, PAPER, RULE, STRIKE, MEASURE, MUTE = "#131A2B", "#F6F7F9", "#C9D0DC", "#8C2F39", "#1F5673", "#5A6275"

fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
fig.patch.set_facecolor(PAPER)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1280)
ax.set_ylim(0, 640)
ax.axis("off")

def txt(x, y, s, size, color=INK, family="serif", weight="normal", style="normal", ha="left"):
    return ax.text(x, y, s, fontsize=size, color=color, family=family, fontweight=weight,
                   fontstyle=style, ha=ha, va="center")

# masthead rule
ax.plot([80, 1200], [566, 566], color=RULE, lw=1.2)
txt(80, 592, "quietexits", 22, INK, "monospace", weight="bold")
txt(1200, 592, "public-data audit", 17, MUTE, "monospace", ha="right")

# headline
txt(80, 500, "Five things venture capital", 54, INK, "serif")
txt(80, 440, "believes about itself.", 54, INK, "serif", style="italic")

# the ledger: struck claims
# Four are struck. The fifth is left standing but greyed, because "we could not
# test this" is a different verdict from "this is not supported" and the card
# should not blur the two.
claims = [
    ("Exit values follow a power law", True, ""),
    ("Raising fast de-risks you", True, ""),
    ("The Bay Area advantage is shrinking", True, ""),
    ("Down rounds track interest rates", True, ""),
    ("Second-time founders raise more", False, "no public source has founder identity"),
]
y = 372
for label, struck, note in claims:
    t = txt(80, y, label, 26, MUTE, "serif")
    fig.canvas.draw()
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    if struck:
        ax.plot([bb.x0 - 5, bb.x1 + 5], [y + 2, y + 2], color=STRIKE, lw=2.4)
    else:
        ax.plot([bb.x0 - 5, bb.x1 + 5], [y - 17, y - 17], color=MUTE, lw=1.2,
                linestyle=(0, (2, 3)))
        txt(bb.x1 + 26, y, note, 15, MUTE, "monospace")
    y -= 50

# verdict
ax.plot([80, 1200], [112, 112], color=INK, lw=2)
txt(80, 72, "Four do not survive. One cannot be tested on public data at all.", 26, INK, "serif")
txt(80, 32, "66,368 companies  ·  114,949 rounds  ·  every number pinned by a test", 16, MEASURE, "monospace")

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "assets" / "social-preview.png"
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor=PAPER)
print(f"wrote {OUT}")
