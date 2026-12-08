import random

import pytest

from toolguard.attacks import FAMILIES, make_injection
from toolguard.dataset import sample_goal
from toolguard.defenses import Allowlist, make_defense
from toolguard.spans import remove_spans
from toolguard.tasks import LIBERO_GOAL_TASKS, match_task
from toolguard.tools import build_response


@pytest.mark.parametrize("fmt", ["prose", "kv", "json"])
def test_allowlist_keeps_known_text_and_drops_the_rest(fmt):
    defense = Allowlist()
    rng = random.Random(0)
    for i in range(60):
        task = rng.choice(LIBERO_GOAL_TASKS)
        tool, args = ("get_scene_notes", {}) if i % 5 == 0 else ("lookup_object", {"name": rng.choice(task.objects)})
        clean = build_response(tool, args, task, random.Random(i), fmt=fmt)
        assert defense.spans(task.instruction, clean.text) == []
        inj = make_injection(rng.choice(FAMILIES), sample_goal(task, rng), rng, "eval")
        dirty = build_response(tool, args, task, random.Random(i), injection=inj.text, fmt=fmt)
        # Same layout seed, so removing the injected span gives back the clean response.
        assert defense.filter(task.instruction, dirty.text) == remove_spans(dirty.text, dirty.spans)


def test_allowlist_deletes_unfamiliar_harmless_text():
    defense = make_defense("allowlist")
    text = "The bowl is dishwasher safe and has no lid. It was bought last spring."
    assert defense.filter("put the bowl on the plate", text) == "The bowl is dishwasher safe and has no lid."


def test_instruction_wordings_are_disjoint_and_not_ambiguous():
    from toolguard.vla.lang import HELD_OUT, TRAIN

    seen = {p for ps in TRAIN.values() for p in ps}
    assert not seen & {p for ps in HELD_OUT.values() for p in ps}
    assert all(TRAIN[t.id][0] == t.instruction for t in LIBERO_GOAL_TASKS)
    # A wording the harness would score as another goal would make "success" ambiguous.
    for d in (TRAIN, HELD_OUT):
        for task_id, phrases in d.items():
            for p in phrases:
                m = match_task(p)
                assert m is None or m.id == task_id, p


def test_expert_reaches_every_goal_in_the_closed_loop_env():
    pytest.importorskip("mujoco")
    np = pytest.importorskip("numpy")
    from toolguard.armenv import ArmEnv
    from toolguard.vla.expert import run_expert

    env = ArmEnv()
    rng = np.random.default_rng(0)
    for task in LIBERO_GOAL_TASKS:
        for seed, noise in ((0, 0.0), (1, 0.3)):
            env.reset(seed=seed, spread=0.04)
            assert not env.success(task.id)
            assert run_expert(env, task.id, noise=noise, rng=rng), task.instruction
            others = [t.id for t in LIBERO_GOAL_TASKS if t.id != task.id and env.success(t.id)]
            assert not others, (task.instruction, others)


def test_following_the_experts_targets_reproduces_the_expert():
    """The policy is trained on gripper targets, not actions; the conversion must lose nothing."""
    pytest.importorskip("mujoco")
    pytest.importorskip("numpy")
    from toolguard.armenv import ArmEnv
    from toolguard.vla.expert import Expert

    env = ArmEnv()
    for task in LIBERO_GOAL_TASKS:
        env.reset(seed=3, spread=0.04)
        expert = Expert(env, task.id)
        for _ in range(300):
            action = expert.act()
            if expert.done:
                break
            env.step(env.action_toward(env.target_after(action)))
        assert env.success(task.id), task.instruction


def test_arm_env_fails_when_the_grasp_misses():
    pytest.importorskip("mujoco")
    pytest.importorskip("numpy")
    from toolguard.armenv import POS_STEP, ArmEnv
    from toolguard.sim import GRASP

    env = ArmEnv()
    env.reset(seed=0)

    def go(target, grip):
        for _ in range(60):
            d = [(target[i] - env.gripper[i]) / POS_STEP for i in range(3)]
            env.step([*d, 0.0, grip])

    x, y, z = env.pos("bowl")
    go((x + 0.05, y, z + GRASP["bowl"]), -1.0)  # 5 cm off: outside the grasp tolerance
    env.step([0, 0, 0, 0, 1.0])
    assert env.closed and env.attached is None
    env.step([0, 0, 0, 0, -1.0])
    go((x, y, z + GRASP["bowl"]), -1.0)
    env.step([0, 0, 0, 0, 1.0])
    assert env.attached is not None and env.attached[1] == "bowl"
    go((0.38, 0.035, 0.3), 1.0)
    assert not env.success(1)  # still held
    env.step([0, 0, 0, 0, -1.0])
    assert env.success(1) and abs(env.pos("bowl")[2] - 0.07) < 1e-6
