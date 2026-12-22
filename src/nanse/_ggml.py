"""The tensor types of ggml, the library under llama.cpp, and the bytes each one takes."""

from typing import NamedTuple

# Where the table below comes from, so a reader can check it against a newer llama.cpp.
LLAMA_CPP = "71cc0a444e7dd81c600c660a3a863158bc7e2ddf"


class GgmlType(NamedTuple):
    """A tensor type: its name, and how many weights a block of it holds in how many bytes."""

    name: str
    block: int
    size: int


# Every type ggml.h numbers, with ggml_blck_size and ggml_type_size as llama.cpp at
# LLAMA_CPP (2026-12-21) gives them. Names are written as GGUF tools show them.
TYPES = {
    number: GgmlType(name, block, size)
    for number, name, block, size in (
        (0, "F32", 1, 4),
        (1, "F16", 1, 2),
        (2, "Q4_0", 32, 18),
        (3, "Q4_1", 32, 20),
        (6, "Q5_0", 32, 22),
        (7, "Q5_1", 32, 24),
        (8, "Q8_0", 32, 34),
        (9, "Q8_1", 32, 36),
        (10, "Q2_K", 256, 84),
        (11, "Q3_K", 256, 110),
        (12, "Q4_K", 256, 144),
        (13, "Q5_K", 256, 176),
        (14, "Q6_K", 256, 210),
        (15, "Q8_K", 256, 292),
        (16, "IQ2_XXS", 256, 66),
        (17, "IQ2_XS", 256, 74),
        (18, "IQ3_XXS", 256, 98),
        (19, "IQ1_S", 256, 50),
        (20, "IQ4_NL", 32, 18),
        (21, "IQ3_S", 256, 110),
        (22, "IQ2_S", 256, 82),
        (23, "IQ4_XS", 256, 136),
        (24, "I8", 1, 1),
        (25, "I16", 1, 2),
        (26, "I32", 1, 4),
        (27, "I64", 1, 8),
        (28, "F64", 1, 8),
        (29, "IQ1_M", 256, 56),
        (30, "BF16", 1, 2),
        (34, "TQ1_0", 256, 54),
        (35, "TQ2_0", 256, 66),
        (39, "MXFP4", 32, 17),
        (40, "NVFP4", 64, 36),
        (41, "Q1_0", 128, 18),
        (42, "Q2_0", 64, 18),
        (43, "F8_E4M3", 1, 1),
        (143, "PTQ1_0", 128, 28),
    )
}

BY_NAME = {kind.name: kind for kind in TYPES.values()}

# Types ggml once had and llama.cpp no longer loads from a file, by their old numbers.
REMOVED = {
    4: "Q4_2",
    5: "Q4_3",
    31: "Q4_0_4_4",
    32: "Q4_0_4_8",
    33: "Q4_0_8_8",
    36: "IQ4_NL_4_4",
    37: "IQ4_NL_4_8",
    38: "IQ4_NL_8_8",
}
