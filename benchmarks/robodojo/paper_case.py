"""Opt-in, immutable single-case selection for paired paper evaluations."""
from functools import lru_cache
import hashlib
import importlib
import json
import os
from pathlib import Path

CASE_ENV = 'ROBODOJO_PAPER_CASE'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=16)
def _load(filename):
    spec = json.loads(Path(filename).read_text())
    require(spec['reset_seed'] == spec['layout_id'], 'Paper reset seed must equal layout ID')
    require(spec['simulator_initial_seed'] == 0, 'Native startup only supports simulator seed 0')
    require(spec['variant'] in {'standard', 'random'}, 'Unknown paper case variant')
    expected_task = spec['task'] + ('_random' if spec['variant'] == 'random' else '')
    require(spec['runtime_task'] == expected_task, 'Paper task/variant mismatch')
    require(spec['step_limit'] > 0, 'Invalid paper step limit')
    require(file_sha(spec['recipe_path']) == spec['recipe_sha256'], 'Frozen recipe changed')
    return spec


def current_case():
    filename = os.environ.get(CASE_ENV)
    return _load(filename) if filename else None


def case_recipe(task, fallback):
    spec = current_case()
    if spec is None:
        return fallback
    require(task == spec['runtime_task'], 'Planner task differs from paper case')
    return Path(spec['recipe_path']).read_text().strip()


def restrict_seed_manager(manager, spec, root, completed=(), abandoned=()):
    """Keep exactly the frozen layout, even when native code abandons a seed."""
    require(manager.task_name == spec['runtime_task'], 'Native task differs from paper case')
    require(manager.config.get('seed', 0) == spec['eval_seed'], 'Native eval seed differs from paper case')
    require(manager.num_envs == 1, 'Paper cases require a single native environment')
    selected = spec['layout_id']
    require(selected in manager.seed_info, 'Requested layout ID does not exist')
    actual = Path(manager.seed_info[selected]['scene_layout']).resolve()
    require(actual == (root / spec['layout']['path']).resolve(), 'Native layout index resolved a different asset')
    for record in [spec['layout'], *spec['native_support_trajectories']]:
        require(file_sha(root / record['path']) == record['sha256'], 'Paper asset changed: ' + record['path'])
    excluded = set(completed or ()) | set(abandoned or ())
    require(excluded <= {selected}, 'Resume manifest contains a different layout')
    manager.seed_list = [] if selected in excluded else [selected]
    manager.st_idx = manager.idx = 0
    manager.ed_idx = len(manager.seed_list)
    manager._current_batch_seeds = None
    print('[paper case] ' + json.dumps(dict(case_id=spec['case_id'], layout_id=selected,
        reset_seed=spec['reset_seed'], eval_seed=spec['eval_seed'],
        layout_sha256=spec['layout']['sha256'], remaining=manager.seed_list)), flush=True)


def install_native_case(root):
    spec = current_case()
    if spec is None:
        return
    # Both modules are CPU-only; task classes themselves load after AppLauncher.
    from env.seed_manager.seed_manager import SeedManager
    original_init = SeedManager.init_eval

    def init_eval(self, completed_layout_ids=None, abandoned_layout_ids=None):
        original_init(self, completed_layout_ids, abandoned_layout_ids)
        restrict_seed_manager(self, spec, root, completed_layout_ids, abandoned_layout_ids)

    SeedManager.init_eval = init_eval
    registry = importlib.import_module('task.RoboDojo.task_registry')
    original_load = registry.load_task_class
    patched = set()

    def load_task(task):
        require(task == spec['runtime_task'], 'Loaded task differs from paper case')
        name, cls = original_load(task)
        if cls not in patched:
            original_constructor = cls.__init__

            def constructor(self, config, app, **kwargs):
                require(list(config.sim.seed) == [spec['simulator_initial_seed']], 'Simulator startup seed mismatch')
                original_constructor(self, config, app, **kwargs)
                require(self.step_lim == spec['step_limit'], 'Native step budget differs from paper case')
                # self.dt is the physics tick; Direct reports the observation/
                # action period, defined by ObsManager.collect_freq.
                frequency = config.eval_cfg.get('observation', {}).get('collect_freq', 0)
                require(frequency > 0 and abs(1 / frequency - spec['control_dt']) < 1e-8,
                        'Native control dt differs from paper case')
                print(f"[paper case] budget={self.step_lim} control_dt={1 / frequency} physics_dt={self.dt}", flush=True)

            cls.__init__ = constructor
            # Hold the raw instruction fixed to the matched Terra episode as
            # well as reusing its full planner recipe in case_recipe().
            cls.gen_instruction = lambda self, env_idx: [spec['terra_instruction']]
            patched.add(cls)
        return name, cls

    registry.load_task_class = load_task
    # Native os.execv restarts would enter main.py directly and lose these hooks.
    # Use the launcher's bounded fresh-process retry, which reinstalls them.
    os.environ['ROBODOJO_FATAL_RESTART_COUNT'] = '3'
