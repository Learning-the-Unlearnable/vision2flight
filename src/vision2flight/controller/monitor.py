"""Read completed validation rows without sharing a GPU context with training."""
import csv

import pygame as pg


def history(run):
    with (run/"metrics.csv").open() as file:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)
                if row.get("collision") and all(row.values())]


def panel(screen, font, rows, active):
    def label(text, y, color="#eaf4ff"):
        screen.blit(font.render(text, True, color), (1040, y))

    latest = rows[-1]
    label("TRAINING   /   PPO", 16, "#72e7cf")
    label(f"Live update {latest['update']:.0f}", 54)
    label(f"Samples     {latest['samples']:,.0f}", 80)
    label(f"Replay      {active:.0f}", 106)
    label(f"Reward      {latest['reward']:.4f}", 132)
    label("MUJOCO   /   VALIDATION", 185, "#72e7cf")
    label(f"Rings       {latest['rings']:.1f} / 6", 220)
    label(f"Collision   {latest['collision']:.0%}", 246)
    for i, (name, key, color) in enumerate([
        ("RMS cm", "rms_cm", "#72e7cf"), ("Peak cm", "peak_cm", "#ffe460"),
        ("Tilt deg", "tilt_deg", "#ffa075"), ("Yaw err deg", "yaw_deg", "#a2c6ff")
    ]):
        y = 292 + 125*i
        values = [r[key] for r in rows]
        label(f"{name:<13}{values[-1]:6.2f}", y, color)
        pg.draw.rect(screen, "#203144", (1040, y+28, 230, 76))
        if len(values) > 1:
            points = [(1040+228*j/(len(values)-1), y+102-70*v/max(max(values), .001))
                      for j, v in enumerate(values)]
            pg.draw.lines(screen, color, False, points, 2)
    label("Left/right   checkpoint", 796)
    label("R   load latest & restart", 822)
