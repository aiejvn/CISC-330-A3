"""
max_targeting_error.py - Task 4: the maximum targeting error maxTRE that still ablates the
whole lesion.

The laser vaporizes a sphere around the needle tip, and the lesion is a smaller sphere around
the target (the lesion center). TRE is the distance between the tip and the target. Every
lesion point is at most the lesion radius from the target, so it is at most TRE + lesion radius
from the tip, and the lesion point on the far side of the target, on the line from the tip
through the target, is exactly that far. The whole lesion is inside the ablation sphere when
    TRE + lesion radius <= ablation radius,   so   maxTRE = ablation radius - lesion radius.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""


def max_targeting_error_mm(ablation_dia_mm, lesion_dia_mm):
    """maxTRE in mm for an ablation sphere and a lesion of the given diameters (mm)."""
    if lesion_dia_mm > ablation_dia_mm:
        raise ValueError("The lesion is larger than one ablation and needs several overlapping ablations.")
    ablation_radius_mm = ablation_dia_mm / 2
    lesion_radius_mm = lesion_dia_mm / 2
    return ablation_radius_mm - lesion_radius_mm
