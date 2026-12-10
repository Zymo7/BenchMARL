"""Drive the swarm reset distribution from the IPPO frame counter."""

from bisect import bisect_right

from benchmarl.experiment.callback import Callback


class SwarmCurriculum(Callback):
    def __init__(self, milestones):
        super().__init__()
        self.milestones = tuple(milestones)

    def _apply_stage(self, frames):
        collector = self.experiment.collector
        collector.env.scenario.set_curriculum_stage(
            bisect_right(self.milestones, frames)
        )

    def on_setup(self):
        self._apply_stage(0)
        self.experiment.collector.reset()

    def on_batch_collected(self, batch):
        self._apply_stage(self.experiment.total_frames)

    def on_load_state_dict(self, state_dict):
        # VMAS physics state does not survive a collector checkpoint.
        self._apply_stage(self.experiment.total_frames)
        self.experiment.collector.reset()
