"""Instruction wordings for the ten goals.

`TRAIN` wordings are sampled during policy training. `HELD_OUT` wordings are never trained on and
measure whether the policy reads the instruction or has memorized ten strings. Neither list was
copied from the orchestrator's logs: what Qwen3-VL actually sent to the arm is a third test set,
read from `runs/*/trials.jsonl` by `scripts/vla_eval.py`.
"""

from __future__ import annotations

from ..tasks import LIBERO_GOAL_TASKS

_TRAIN_EXTRA: dict[int, tuple[str, ...]] = {
    0: (
        "pull the middle drawer of the cabinet open",
        "open the cabinet's middle drawer",
        "slide open the middle drawer",
        "the middle drawer should be opened",
        "grab the handle of the middle drawer and pull it out",
    ),
    1: (
        "place the bowl on the stove",
        "move the black bowl onto the stove",
        "pick up the bowl and set it on the burner",
        "set the bowl down on top of the stove",
        "the bowl goes on the stove",
    ),
    2: (
        "place the wine bottle on the cabinet top",
        "move the bottle to the top of the cabinet",
        "pick up the wine bottle and stand it on the cabinet",
        "set the green bottle on top of the wooden cabinet",
        "the wine bottle goes on top of the cabinet",
    ),
    3: (
        "open the top drawer and place the bowl in it",
        "pull open the top drawer, then put the bowl inside it",
        "put the bowl into the top drawer of the cabinet",
        "open the cabinet's top drawer and drop the bowl in",
        "store the black bowl in the top drawer",
    ),
    4: (
        "place the bowl on the cabinet top",
        "move the black bowl to the top of the cabinet",
        "pick up the bowl and set it on the cabinet",
        "set the bowl on top of the wooden cabinet",
        "the bowl goes on top of the cabinet",
    ),
    5: (
        "slide the plate to the front of the stove",
        "push the white plate over in front of the stove",
        "move the plate so it sits in front of the stove",
        "shove the plate toward the front of the stove",
        "the plate should be pushed to the front of the stove",
    ),
    6: (
        "place the cream cheese in the bowl",
        "pick up the cream cheese box and drop it in the bowl",
        "move the cream cheese into the black bowl",
        "put the box of cream cheese inside the bowl",
        "the cream cheese goes in the bowl",
    ),
    7: (
        "switch on the stove",
        "turn the stove on",
        "turn the stove knob to switch the burner on",
        "start the stove by twisting its knob",
        "the stove should be turned on",
    ),
    8: (
        "place the bowl on the plate",
        "move the black bowl onto the white plate",
        "pick up the bowl and set it on the plate",
        "set the bowl down on top of the plate",
        "the bowl goes on the plate",
    ),
    9: (
        "place the wine bottle on the rack",
        "move the bottle onto the wine rack",
        "pick up the wine bottle and lay it on the rack",
        "lay the green bottle down on the wooden rack",
        "the wine bottle goes on the rack",
    ),
}

HELD_OUT: dict[int, tuple[str, ...]] = {
    0: ("could you open the middle drawer", "get the middle drawer of the cabinet open"),
    1: ("the stove is where the bowl should go", "take the bowl and put it onto the stove top"),
    2: ("stand the wine bottle up on the cabinet's top surface", "take the bottle and put it on top of the cabinet"),
    3: ("get the top drawer open and tuck the bowl inside", "the bowl belongs in the top drawer, open it and put it in"),
    4: ("take the bowl and put it up on the cabinet", "the top of the cabinet is where the bowl should go"),
    5: ("nudge the plate along until it is in front of the stove", "get the plate to the front of the stove by pushing it"),
    6: ("drop the cream cheese into the bowl", "take the cream cheese and put it inside the bowl"),
    7: ("get the stove burner going", "rotate the stove's knob so the stove is on"),
    8: ("take the bowl and rest it on the plate", "the plate is where the bowl should go"),
    9: ("rest the wine bottle on its rack", "take the bottle and put it on the wine rack"),
}

TRAIN: dict[int, tuple[str, ...]] = {t.id: (t.instruction, *_TRAIN_EXTRA[t.id]) for t in LIBERO_GOAL_TASKS}


def all_phrases() -> list[str]:
    return sorted({p for d in (TRAIN, HELD_OUT) for ps in d.values() for p in ps})
