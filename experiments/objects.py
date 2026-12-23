"""YCB objects and the development / confirmation split, drawn once before any optimisation run."""
import random

ALL = """003_cracker_box 004_sugar_box 005_tomato_soup_can 006_mustard_bottle 007_tuna_fish_can 008_pudding_box
009_gelatin_box 010_potted_meat_can 011_banana 013_apple 017_orange 019_pitcher_base 021_bleach_cleanser
022_windex_bottle 024_bowl 025_mug 026_sponge 029_plate 033_spatula 035_power_drill 036_wood_block 037_scissors
040_large_marker 042_adjustable_wrench 043_phillips_screwdriver 044_flat_screwdriver 048_hammer 050_medium_clamp
051_large_clamp 052_extra_large_clamp 053_mini_soccer_ball 054_softball 055_baseball 056_tennis_ball
061_foam_brick 065-a_cups 065-e_cups 065-j_cups 070-a_colored_wood_blocks 071_nine_hole_peg_test
072-a_toy_airplane 077_rubiks_cube""".split()
N_DEV = 14
_order = sorted(ALL)
random.Random(20261223).shuffle(_order)
DEV, CONFIRM = sorted(_order[:N_DEV]), sorted(_order[N_DEV:])
