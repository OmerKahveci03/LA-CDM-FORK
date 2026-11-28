"""Train a DA that never sees the HA (ablation A7, docs/ABLATION_A7_SOLO_DA.md).

Runs the unchanged training function of ``src/train_frozen_ha.py`` (H3) with two swaps:
- the environment is ``HiddenHAEnvironment``: the frozen HA is still computed and logged after every
  test, but its hypothesis is never added to the DA's transcript, so the DA learns alone;
- the trainer also gets ``RestoreAdapterCallback`` (the multi-adapter resume fix, src/utils/peft_resume.py).
Same arguments as src/train_frozen_ha.py.
"""

import hydra
from omegaconf import DictConfig

import src.train_frozen_ha as h3
from src.environment.hidden_ha_environment import HiddenHAEnvironment
from src.trainer.cdm_grpo_trainer import CDMGRPOTrainer
from src.utils.peft_resume import RestoreAdapterCallback


@hydra.main(version_base=None, config_path="../configs", config_name="defaults")
def main(cfg: DictConfig):
    resume = cfg.training.resume_from_checkpoint

    class Trainer(CDMGRPOTrainer):
        def __init__(self, *args, callbacks=None, **kwargs):
            super().__init__(*args, callbacks=[RestoreAdapterCallback(resume), *(callbacks or [])], **kwargs)

    h3.FrozenHAEnvironment = HiddenHAEnvironment
    h3.CDMGRPOTrainer = Trainer
    print("[A7] solo DA: the HA is computed and logged but never shown to the DA", flush=True)
    return h3.main.__wrapped__(cfg)


if __name__ == "__main__":
    main()
