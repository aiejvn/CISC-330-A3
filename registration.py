"""
registration.py - Task 1: the transformation F_rob<-MRI from the MRI frame to the robot frame.

The three markers M1, M2, M3 on the end effector define one marker frame F_mar. We know the
markers' coordinates in F_rob from the robot design, and the scanner gives the same markers
in F_MRI. Building F_mar from each set gives F_rob<-mar and F_MRI<-mar, and then
    F_rob<-MRI = F_rob<-mar F_mar<-MRI,   where F_mar<-MRI = (F_MRI<-mar)^-1.
A target p found in the MRI image then maps to the robot as p_rob = F_rob<-MRI p_MRI.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import config
from geometry import invert_rigid
from frames import frame_from_three_points


def mri_to_robot_transform(M1_mri_mm, M2_mri_mm, M3_mri_mm):
    """
    F_rob_from_mri (4, 4) from the markers M1, M2, M3 observed in the MRI frame (each (3,), mm).
    The markers' coordinates in F_rob are config.MARKERS_ROB_mm.
    """
    F_rob_from_mar = frame_from_three_points(*config.MARKERS_ROB_mm)
    F_mri_from_mar = frame_from_three_points(M1_mri_mm, M2_mri_mm, M3_mri_mm)
    F_mar_from_mri = invert_rigid(F_mri_from_mar)
    return F_rob_from_mar @ F_mar_from_mri
