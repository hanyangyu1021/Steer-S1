"""Execution evidence reaches planning without replaying full action traces."""
import base64
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from benchmarks.robodojo.gpt.visual.controller import create_robodojo_visual_controller
from benchmarks.robodojo.gpt.visual_wam.online import (
    RoboDojoGPTVisualWAMPolicy, _gripper_summary, _motion_summary,
)
from benchmarks.robodojo.gpt.visual_wam.test_online import Planner, WAM, guidance, observation


class Client:
    def __init__(self, workspace=None, reject_second=False):
        self.workspace = workspace
        self.reject_second = reject_second
        self.states = []
        self.histories = []
        self.images = []

    def reset_episode(self):
        pass

    def start_episode(self, *args, **kwargs):
        pass

    def save_observation_image(self, decision, camera, data_url):
        if self.workspace is None:
            return None
        path = self.workspace / 'observations' / f'{decision:04d}' / f'{camera}.jpg'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data_url.split(',', 1)[1]))
        return str(path)

    def decide(self, content, output_schema, history):
        state = json.loads(content[0]['text'].rsplit('\n', 1)[1])
        self.states.append(state)
        self.histories.append(json.loads(json.dumps(history)))
        self.images.append([item for item in content if item['type'] == 'image_url'])
        value = guidance(state['request_id'])
        value['coordinate_frame'] = 'vlm_tshape'
        value['target_bboxes'] = [[0.2, 0.2, 0.5, 0.6]]
        value['coarse_trajectories'] = {
            'left': [[0.2, 0.5], [0.25, 0.4], [0.3, 0.35], [0.35, 0.3]],
            'right': [[0.8, 0.5]] * 4,
        }
        if self.reject_second and len(self.states) == 2:
            value.update(mode='give_up', bbox_count=0, target_labels=[], target_bboxes=[],
                         coarse_trajectories={'left': None, 'right': None})
        return {'choices': [{'message': {'content': json.dumps(value)}}]}


@pytest.mark.parametrize('file_tools', [False, True])
def test_actual_motion_reaches_next_plan_and_reprompt_without_extra_images(tmp_path, file_tools):
    client = Client(tmp_path / 'workspace' if file_tools else None, reject_second=True)
    planner = create_robodojo_visual_controller(
        model='test', gpt_backend='chat', base_url=None, client=client,
        log_dir=tmp_path, visual_replay_images=0,
    )
    policy = RoboDojoGPTVisualWAMPolicy(planner, WAM(), chunk_size=4)
    policy.reset()
    policy.update_obs(observation())
    policy.get_action()
    assert 'previous_execution' not in client.states[0]
    before = json.loads((tmp_path / 'episode_0000/chunk_0000_wam.json').read_text())
    assert before['returned_steps'] == 2 and before['native_success'] is None
    assert 'executed_steps' not in before and 'execution_receipt' not in before
    for height, right_dx, pixel, opening in [(0.11, 0.05, 70, 1.0), (0.17, 0.07, 120, 0.3)]:
        obs = observation()
        obs['state']['left_ee_pose'][2] = height
        obs['state']['right_ee_pose'][0] += right_dx
        obs['state']['left_ee_joint_state'][0] = opening
        obs['vision']['cam_head']['color'].fill(pixel)
        policy.update_obs(obs)
    assert len(client.states) == 1  # No GPT call during intermediate observations.
    policy.get_action()
    receipt = client.states[1]['previous_execution']
    assert client.states[2]['previous_execution'] == receipt
    assert receipt['decision'] == 0 and receipt['observations_after_return'] == 2
    assert receipt['observed_tcp_motion']['left'] == {
        'max_cm': 4.0, 'net_cm': 2.0, 'z_end_cm': 2.0, 'down_cm': 4.0,
        'rise_after_low_cm': 6.0,
    }
    assert receipt['native_success'] is None
    # WAM commanded constant openings of 0.4/0.5; report observed 0.3->1->0.3
    # and stationary 0.8 instead, without inferring either grasp or release.
    assert receipt['observed_gripper_motion']['left'] == {
        'start': 0.3, 'end': 0.3, 'range': [0.3, 1.0],
        'events': ['opening', 'closing'], 'event_count': 2,
    }
    assert receipt['observed_gripper_motion']['right']['events'] == []
    assert receipt['observed_gripper_motion']['right']['start'] == 0.8
    assert len(json.dumps(receipt, separators=(',', ':'))) < 1100
    assert all(len(images) == 1 for images in client.images)
    assert all('previous_execution' not in json.dumps(h) and 'observed_tcp_motion' not in json.dumps(h)
               and 'observed_gripper_motion' not in json.dumps(h)
               for h in client.histories)
    chunk = json.loads((tmp_path / 'episode_0000/chunk_0000_wam.json').read_text())
    assert np.asarray(chunk['observed_tcp_poses']['samples']).shape == (3, 2, 9)
    np.testing.assert_allclose(chunk['observed_gripper_states']['samples'],
                               [[0.3, 0.8], [1.0, 0.8], [0.3, 0.8]])
    assert [frame['observation_offset'] for frame in chunk['evidence_frames']] == [1, 2]
    if file_tools:
        frames = json.loads((client.workspace / receipt['evidence']).read_text())
    else:
        assert 'evidence' not in receipt  # No inaccessible paths sent to API-only agents.
        frames = chunk['evidence_frames']
    for frame, pixel in zip(frames, (70, 120)):
        path = Path(frame['head_image'])
        if not path.is_absolute():
            path = client.workspace / path
        with Image.open(path) as image:
            assert image.getpixel((0, 0)) == (pixel,) * 3
    rejected = json.loads((tmp_path / 'episode_0000/chunk_0001_wam.json').read_text())
    assert rejected['returned_steps'] == 0 and 'execution_receipt' not in rejected
    policy.update_obs(observation())
    policy.get_action()
    assert client.states[-1]['previous_execution']['decision'] == 2
    assert 'observed_tcp_motion' not in json.dumps(client.histories[-1])


@pytest.mark.parametrize('finish', ['reset', 'close'])
@pytest.mark.parametrize('observed', [False, True])
def test_partial_execution_and_episode_boundary(tmp_path, finish, observed):
    planner = Planner(tmp_path)
    policy = RoboDojoGPTVisualWAMPolicy(planner, WAM(), chunk_size=4)
    policy.reset()
    policy.update_obs(observation())
    policy.get_action()
    if observed:
        policy.update_obs(observation())
    getattr(policy, finish)()
    chunk = planner.chunks[-1]
    receipt = chunk['execution_receipt']
    assert receipt['returned_steps'] == 2
    assert receipt['observations_after_return'] == int(observed)
    assert (receipt['observed_tcp_motion'] is not None) == observed
    assert (receipt['observed_gripper_motion'] is not None) == observed
    assert receipt['native_success'] is None
    assert len(chunk['evidence_frames']) == int(observed)
    if finish == 'reset':
        policy.update_obs(observation())
        policy.get_action()
        assert planner.predict_kwargs['previous_execution'] is None


def test_repeated_stalled_motion_is_advisory_and_does_not_skip_wam(tmp_path):
    planner, wam = Planner(tmp_path), WAM()
    policy = RoboDojoGPTVisualWAMPolicy(planner, wam, chunk_size=4)
    policy.reset()
    policy.update_obs(observation())
    for _ in range(3):
        assert len(policy.get_action()) == 2
        policy.update_obs(observation())
    assert len(wam.payloads) == 6
    assert 'review' in planner.predict_kwargs['previous_execution']


def test_summary_size_independent_of_chunk_length_and_preserves_return_motion():
    samples = np.zeros((1001, 2, 9))
    samples[500, 0, 2] = -0.04
    summary = _motion_summary(samples)
    assert summary['left']['down_cm'] == 4.0
    assert summary['left']['rise_after_low_cm'] == 4.0
    assert summary['left']['net_cm'] == 0.0
    assert len(json.dumps(summary)) < 260
    assert 'trace' not in json.dumps(summary)


@pytest.mark.parametrize('values, events', [
    ([0.37, 0.38, 0.36, 0.38, 0.37], []),  # Sensor noise while holding.
    ([1.0, 0.95, 0.90, 0.85, 0.70, 0.55], ['closing']),  # Partial closure.
    ([0.37, 0.6, 1.0, 0.7, 0.37], ['opening', 'closing']),
    ([1.0, 0.5, 0.37, 0.7, 1.0], ['closing', 'opening']),
    ([0.37], []),
])
def test_gripper_motion_preserves_direction_and_suppresses_noise(values, events):
    samples = np.column_stack([values, np.full(len(values), 0.5)]).astype(np.float32)
    result = _gripper_summary(samples)
    assert result['left']['events'] == events
    assert result['left']['event_count'] == len(events)
    assert result['right']['events'] == []


def test_gripper_cycle_summary_is_bounded_and_counts_omitted_events():
    samples = np.column_stack([np.tile([0.35, 1.0], 500), np.full(1000, 0.5)])
    result = _gripper_summary(samples)
    assert result['left']['events'] == ['opening', 'closing', 'opening', 'closing']
    assert result['left']['event_count'] == 999
    assert len(json.dumps(result)) < 350


@pytest.mark.parametrize("kind", ["random", "stationary", "monotone"])
def test_streaming_evidence_keeps_at_most_two_images_and_matches_full_trace(kind):
    from benchmarks.robodojo.gpt.visual_wam.online import _PendingExecution, _evidence_offsets
    rng = np.random.default_rng(42)
    start = np.zeros((2, 9), dtype=np.float32)
    pending = _PendingExecution(0, {}, start, np.zeros(2))
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    poses = start.copy()
    for index in range(1, 129):
        if kind == "random":
            poses = rng.normal(0, .05, (2, 9)).astype(np.float32)
        elif kind == "monotone":
            poses = start.copy()
            poses[:, 2] = -index / 1000
        rgb.fill(index)
        pending.observe(poses.copy(), rgb, np.zeros(2))
        expected = _evidence_offsets(np.stack([start, *pending.observations]))
        assert sorted(pending.evidence_images) == expected
        assert len(pending.evidence_images) <= 2
        for offset, saved in pending.evidence_images.items():
            assert int(saved[0, 0, 0]) == offset
    rgb.fill(0)
    assert all(int(saved[0, 0, 0]) == offset for offset, saved in pending.evidence_images.items())
