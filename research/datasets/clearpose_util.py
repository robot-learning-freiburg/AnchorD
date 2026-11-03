from typing import Literal

type CPSplit = Literal[
    "heavy_occlusion",
    "new_background",
    "opaque_objects",
    "transluent_cover",
    "non_planar",
    "liquid",
    "train",
    "full",
]

type CPTestset = Literal[
    "heavy_occlusion",
    "new_background",
    "opaque_objects",
    "transluent_cover",
    "non_planar",
    "liquid",
]

# Test sets as specified in the ClearPose dataset paper.
# 1) Heavy occlusion: set2: all, set3: all
# 2) new background: set1: scene5, set4-7: scene6
# 3) with opaque objects: set8: scene1,2,3
# 4) translucent cover: set8: scene4, set9: scene7,8
# 5) non planar: set8: scene5, set9: scene11,12
# 6) filled with liquid: set8: scene6, set9: scene9,10

TEST_SET_MAPPING: dict[CPTestset, dict[int, list[int]]] = {
    "heavy_occlusion": {2: [1, 3, 4, 5, 6], 3: [1, 3, 4, 8, 11]},
    "new_background": {
        1: [5],
        4: [6],
        5: [6],
        6: [6],
        7: [6],
    },
    "opaque_objects": {8: [1, 2, 3]},
    "transluent_cover": {
        8: [4],
        9: [7, 8],
    },
    "non_planar": {
        8: [5],
        9: [11, 12],
    },
    "liquid": {
        8: [6],
        9: [9, 10],
    },
}
