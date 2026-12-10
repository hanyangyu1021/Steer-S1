"""One output layout for RoboDojo runs; retain compatibility with existing runs."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


OUTPUT_LAYOUT_VERSION = 4


@dataclass(frozen=True)
class RunLayout:
    root: Path
    version: int = OUTPUT_LAYOUT_VERSION

    @classmethod
    def from_run_dir(cls, root: Path):
        root = Path(root)
        plan = root / "plan.json"
        version = json.loads(plan.read_text()).get("output_layout_version", 1) if plan.is_file() else 1
        return cls(root, version)

    @property
    def logs(self):
        return self.root / "logs" if self.version >= 2 else self.root

    @property
    def runtime(self):
        return self.root / "runtime" if self.version >= 2 else self.root

    @property
    def guidance_ready(self):
        return self.runtime / "gpt_guidance.ready"

    def audit_file(self, task):
        if self.version >= 2:
            return self.root / "checks" / f"{task}.json"
        return self.root / f"{task}_artifacts.json"

    def gpt_task_dir(self, task):
        path = self.root / "gpt" / task
        path.mkdir(parents=True, exist_ok=True)
        return path

    def videos_dir(self, task, gpt_visual):
        return self.root / "gpt" / task / "videos" if gpt_visual else self.root / "videos" / task

    def link_native_videos(self, native, task, gpt_visual):
        """Redirect RoboDojo's hardcoded per-run result directory into this run."""
        if self.version < 4:
            return
        target = self.videos_dir(task, gpt_visual)
        if native.is_symlink():
            # A resumed run may retain the link after its video directory was
            # removed. Repair only links owned by this layout.
            if native.resolve() == target.resolve():
                target.mkdir(parents=True, exist_ok=True)
            return
        if native.exists():
            return
        target.mkdir(parents=True, exist_ok=True)
        native.parent.mkdir(parents=True, exist_ok=True)
        native.symlink_to(target, target_is_directory=True)

    def create(self):
        for path in [self.logs, self.runtime, self.audit_file("task").parent]:
            path.mkdir(parents=True, exist_ok=True)
