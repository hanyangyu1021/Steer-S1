# RoboDojo observation history

Memory is enabled by default in `finetune_robodojo`:

```bash
python scripts/train.py --config-name finetune_robodojo
```

Use this config with the normal distributed launcher as well. To disable memory
for an ablation, append `dataloader.history.enabled=false`. The shared RoboDojo
dataloader default remains `false`; this finetune experiment overrides it to
`true`. Use a separate `training.output_path` when comparing history/no-history runs.

The defaults in `configs/dataloader/robodojo.yaml` follow the sampling recipe in
[VPP2](https://github.com/roboterax/video-prediction-policy-2), particularly
`configs/robodojo/train_100k.yaml` and `src/vpp2/policy.py`:

Reference revision: `a103a1e1784d3e45014549a82238894d3ed85959`.

```yaml
history:
  enabled: false
  frames: 8
  stride: 25
  stride_choices: [21, 23, 25, 27, 29]
  stride_probs: [0.07, 0.07, 0.72, 0.07, 0.07]
  jitter_probability: 0.1
  jitter_max_steps: 1
```

`frames` counts seven past observations plus current, with a separate episode
anchor added in front. It must be a positive multiple of four. At the default
settings the RGB condition is:

`[episode_first, t-175, t-150, t-125, t-100, t-75, t-50, t-25, t]`

Negative indices repeat the episode's first image. Strides are native environment
steps, independent of `video_stride`. Training samples the listed stride weights
and independently jitters each past observation by ±1 step with probability 0.1.
Validation and deployment use the fixed `stride`, without jitter. If changing the
deployment stride, also update `stride_choices`/`stride_probs` for the desired
training distribution.

This is an adaptation to Wan2.2 TI2V, not a port of VPP2's Wan2.1 conditioning
channels. History is prepended in RGB time and encoded with the existing causal
VAE. With `num_frames=33, video_stride=4`, the video changes from 9 RGB frames /
3 latents to 17 RGB frames / 5 latents. The first three latents are clean, use
zero diffusion time, and are excluded from video loss; the two future latents
retain their original padding mask. Actions remain the 32 next-state targets,
and proprio remains the current state. No new trainable parameters are added.
The attention mode remains the checkpoint's configured mode.

Historical images are unpainted; current/future images retain their normal
bbox/trajectory prompts. Color and geometric augmentation are shared across the
history and current/future clip. Decoded deployment videos omit the history prefix.

Supported configuration: `wan22_ti2v_5b`, `dual_system/joint_self_attn`,
`correspondence_loss_weight=0`, synchronous policy execution. Finetune with
history before evaluating with history; this switch does not make an old model
memory-trained. Video tokens and therefore compute/memory usage increase.

Deployment reads the saved history settings. Both the plain RoboDojo adapter and
GPT→WAM adapter record each `update_obs` once, including observations between
replans. The WAM `observe` RPC records images without generating actions;
`observation_step` makes repeat requests and action-queue drains idempotent.
Replanning clears only actions; episode reset clears both actions and history.
These adapters support one simulator environment per server. External chunked
clients must likewise send all real observations with monotonically increasing
steps starting at zero; resending one image to drain actions must reuse its step.
