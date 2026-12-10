/* Steer-S1 Project Page — Centralized Content & Data Configuration.
 * To enable arXiv, YouTube, or HuggingFace links later, simply fill in the URLs / youtubeId below. */
window.STEER_CONTENT = {
  shortTitle: 'Steer-S1',
  title: 'Scaling World-Action Models via Steerability Pretraining',
  subtitle: 'A steerable World-Action Model that unifies frontier VLM reasoning (System 2) with fast, fine-grained motor execution (System 1) through large-scale Steerability Pretraining and Guidance Progress Modeling.',

  // Set youtubeId (e.g. 'dQw4w9WgXcQ') to switch the Overview & Theater player from self-hosted Web MP4 to YouTube.
  youtubeId: '6qsdo36M62k',

  // Leave paper / model / video empty to show "Coming Soon"; fill any valid https URL to activate automatically.
  links: {
    paper: 'https://arxiv.org/abs/2612.15277',
    code: 'https://github.com/hanyangyu1021/Steer-S1',
    video: 'https://youtu.be/6qsdo36M62k',
    model: 'https://www.modelscope.ai/models/hanyangyu1021/Steer-S1-ckpt'
  },

  authors: [
    {name: 'Hanyang Yu', url: 'https://hanyangyu1021.github.io/', affiliation: '1,2'},
    {name: 'Haitao Lin', url: 'https://hetolin.github.io/', affiliation: '2', note: '†'},
    {name: 'Qijin She', url: 'https://qijinshe.github.io/', affiliation: '1'},
    {name: 'Wun Lam Yeung', affiliation: '1'},
    {name: 'Yu Liu', url: 'https://rainyrobo.github.io/', affiliation: '3,2'},
    {name: 'Yutong Wang', affiliation: '1'},
    {name: 'Jingbo Zhang', url: 'https://eckertzhang.github.io/', affiliation: '2'},
    {name: 'Zeyu Huang', affiliation: '2'},
    {name: 'He Zhang', affiliation: '2'},
    {name: 'Zeming Li', affiliation: '1'},
    {name: 'Ping Tan', url: 'https://ece.hkust.edu.hk/pingtan', affiliation: '1', note: '†'}
  ],
  affiliations: [
    'The Hong Kong University of Science and Technology',
    'Tencent Robotics X',
    'Jilin University'
  ],
  authorNote: [
    ['†', 'Corresponding Author']
  ],

  // 5 headline KPI cards mirroring the Steer-S1 video finale
  kpis: [
    {value: '6,506h', label: 'SteerData', sub: '700K episodes · 6 sources', tone: 'teal'},
    {value: '+55%', label: 'Scaling Gain', sub: '25% → 80% vs +11% vanilla', tone: 'cyan'},
    {value: '80.1%', label: 'RoboTwin C2R', sub: '90.8% Clean · 69.4% Rand', tone: 'blue'},
    {value: '34.2 / 41.7', label: 'RoboDojo', sub: '34.24% SR · 41.67 progress', tone: 'teal'},
    {value: '22×', label: 'Faster · −96% Tokens', sub: 'vs Direct VLM Control', tone: 'amber'}
  ],

  // Unified 3-Tab + Simulation Stage explorer synced with the V13 Dark-Space visual language
  methodStages: [
    {
      key: 'steerdata',
      tab: 'SteerData',
      accent: 'teal',
      badge: '6,506 Hours · 700K Episodes',
      title: 'SteerData: 6.5K-Hour Cross-Embodiment Steerable Corpus',
      desc: 'Compiled from 6 heterogeneous sources (InternData-A1, DROID, XDOF, AgiBot World 2026, MimicGen, and self-collected demonstrations), aligned to a canonical TCP-centric action frame with subtask language (What), target bounding boxes (Which), and 2D end-effector trajectories (How).',
      video: 'assets/videos/method-steerdata.mp4?v=16',
      poster: 'assets/videos/method-steerdata.webp?v=16',
      pills: [
        {k: 'What', v: 'Subtask instruction'},
        {k: 'Which', v: 'Target bounding boxes'},
        {k: 'How', v: '2D TCP trajectories'}
      ]
    },
    {
      key: 'training',
      tab: 'Training',
      accent: 'teal',
      badge: 'MoT + Flow Matching + GPM',
      title: 'Steerability Pretraining & Guidance Progress Modeling (GPM)',
      desc: 'Couples a Wan2.2-TI2V-5B video backbone with a dedicated action expert via mixed attention. GPM supervises guidance following by rendering tracked target boxes and only the remaining trajectory suffix in predicted future frames, while 30% independent guidance masking teaches one policy to operate both standalone and guided.',
      video: 'assets/videos/method-training.mp4?v=16',
      poster: 'assets/videos/method-training.webp?v=16',
      pills: [
        {k: 'Backbone', v: 'Wan2.2-TI2V-5B + Action Expert'},
        {k: 'Masking', v: 'p = 0.3 Box / Traj dropout'},
        {k: 'Post-train', v: 'Jitter & sparsification aug'}
      ]
    },
    {
      key: 'inference',
      tab: 'Inference',
      accent: 'amber',
      badge: 'System 2 (VLM) + System 1 (~150ms)',
      title: 'Two-System Closed-Loop Execution (S1 Only & S2 + S1)',
      desc: 'Acts autonomously from task instructions alone as System 1 (~150 ms per action chunk). For reasoning, open-world generalization, or one-shot in-context learning, a frontier VLM (System 2) inspects observations, proposes updated subtasks, boxes, and 2D paths, and delegates precision motor control to Steer-S1.',
      video: 'assets/videos/method-inference.mp4?v=16',
      poster: 'assets/videos/method-inference.webp?v=16',
      pills: [
        {k: 'S1 Latency', v: '~150 ms / action chunk'},
        {k: 'S2 Role', v: 'Subtask + BBox + 2D path'},
        {k: 'Efficiency', v: '−96% tokens · up to 22× faster'}
      ]
    },
    {
      key: 'simulation',
      tab: 'Simulation',
      accent: 'cyan',
      badge: 'RoboTwin 2.0 & RoboDojo',
      title: 'Generalization Across 50 RoboTwin 2.0 Tasks & RoboDojo',
      desc: 'Strong standalone manipulation on clean scenes (90.4% C2C) combined with a +13.8 pp jump on randomized RoboTwin C2R scenes (55.6% → 69.4%) under System 2 guidance, and the highest overall score (41.67) and success rate (34.24%) on RoboDojo.',
      video: 'assets/videos/method-sim.mp4?v=14',
      poster: 'assets/videos/method-sim.webp?v=14',
      pills: [
        {k: 'RoboTwin 2.0', v: '80.10% overall (50 tasks)'},
        {k: 'RoboDojo', v: '41.67 avg score · 34.24% SR'},
        {k: 'Precision', v: '25.33% vs 4.00% Direct VLM'}
      ]
    }
  ],

  // SteerData breakdown (exact numbers from dataset_composition.pdf)
  steerDataSources: [
    {name: 'InternData-A1', hoursPct: 59.4, episodesPct: 87.0, color: '#2DD4BF'},
    {name: 'DROID', hoursPct: 19.8, episodesPct: 5.3, color: '#38BDF8'},
    {name: 'XDOF', hoursPct: 12.5, episodesPct: 4.1, color: '#60A5FA'},
    {name: 'AgiBot World 2026', hoursPct: 7.8, episodesPct: 3.0, color: '#FBBF24'},
    {name: 'Self-collected', hoursPct: 0.4, episodesPct: 0.2, color: '#F43F5E'},
    {name: 'MimicGen', hoursPct: 0.2, episodesPct: 0.3, color: '#A78BFA'}
  ],

  // Full video chapter markers (V13 timestamps in seconds)
  videoChapters: [
    {time: 0, label: 'Opening'},
    {time: 14.1, label: 'GPT vs Steer-S1'},
    {time: 28.5, label: 'SteerData & Method'},
    {time: 59.7, label: 'Simulation'},
    {time: 80.3, label: 'Real Manipulation'},
    {time: 110.2, label: 'Reasoning'},
    {time: 140.1, label: 'In-Context Learning'}
  ],

  // Simulation & Ablation quantitative cards
  simBenchmarks: {
    robotwinOverall: {
      title: 'RoboTwin C2R (50 Tasks)',
      note: 'Overall mean across Clean & Randomized splits',
      headline: '80.1',
      delta: '+8.8 pp vs UniWAM · +11.1 pp vs OpenWAM-α',
      bars: [
        {name: 'OpenWAM-α', value: 69.00, tone: 'base'},
        {name: 'UniWAM', value: 71.34, tone: 'base'},
        {name: 'Steer-S1 (S1)', value: 73.00, tone: 'cyan'},
        {name: 'Steer-S1 (S2+S1)', value: 80.10, tone: 'ours'}
      ],
      splits: [
        {label: 'Clean', s1: 90.40, s2: 90.80, gain: '+0.4 pp'},
        {label: 'Randomized', s1: 55.60, s2: 69.40, gain: '+13.8 pp'}
      ]
    },
    guidanceAblation: {
      title: 'Spatial Guidance & Augmentation Ablation',
      note: '8 RoboTwin 2.0 C2R tasks · identical evaluation seeds',
      headline: '80.0',
      delta: '+48.0 pp over language-only · +19.0 pp from aug',
      bars: [
        {name: 'Lang Only', value: 32.0, tone: 'base'},
        {name: '+ Target Box', value: 46.0, tone: 'base'},
        {name: '+ Both (w/o Aug)', value: 61.0, tone: 'muted'},
        {name: '+ 2D Traj', value: 72.0, tone: 'cyan'},
        {name: '+ Both + Aug', value: 80.0, tone: 'ours'}
      ]
    },
    robodojoSpotlight: {
      title: 'RoboDojo & Precision vs Direct VLM',
      note: 'Highest overall progress score (41.67) and success rate (34.24%)',
      headline: '41.67',
      unit: 'pts',
      delta: '6.3× higher Precision SR than Direct GPT-6 Astra',
      metrics: [
        {label: 'RoboDojo Overall Score (S2+S1)', value: 41.67, max: 50, suffix: ' pts', tone: 'ours'},
        {label: 'RoboDojo Overall Success Rate', value: 34.24, max: 50, suffix: '%', tone: 'cyan'},
        {label: 'Precision Tasks · Steer-S1 (S2+S1)', value: 25.33, max: 50, suffix: '%', tone: 'ours'},
        {label: 'Precision Tasks · Direct GPT-6 Astra', value: 4.00, max: 50, suffix: '%', tone: 'rose'}
      ]
    }
  },

  // Direct VLM Control vs Steer-S1 (S2+S1) on 10 RoboDojo tasks (50 episodes)
  vlmComparison: {
    terra: {
      name: 'GPT-6.1 Terra',
      direct: {sr: 0.0, timeMin: 118.0, tokensM: 20.2},
      steer: {sr: 34.0, timeMin: 5.3, tokensM: 0.69},
      speedup: '22×',
      tokenSave: '96.6%',
      note: 'Delegated execution turns 0% direct success into 34% while cutting wall-clock time from 118 min to 5.3 min per episode.'
    },
    astra: {
      name: 'GPT-6 Astra',
      direct: {sr: 26.0, timeMin: 179.0, tokensM: 100},
      steer: {sr: 42.0, timeMin: 18.7, tokensM: 3.5},
      speedup: '9.6×',
      tokenSave: '>96%',
      tokensRelative: true,
      note: 'Raises success from 26% to 42% while cutting episode wall-clock time from 179 min to 18.7 min and reducing VLM tokens by over 96%.'
    }
  },

  // Counterfactual Visual Prompt Steering — 4-Task WAM Prediction Comparison (Dark-Space 1080p)
  steeringDemos: [
    {
      key: 'classify',
      tab: 'Classify Objects',
      accent: 'teal',
      badge: 'RoboDojo · 2×4 Counterfactual Grid',
      title: 'Classify Objects: Steering Placement Across Three Colored Baskets',
      desc: 'Starting from the exact same initial observation, swapping only the visual prompt (target bounding box + 2D trajectory) steers Steer-S1 to predict and execute placement into the White (Left), Blue (Middle), or Red (Right) basket instead of the default unprompted choice.',
      video: 'assets/videos/steering/classify-objects.mp4',
      poster: 'assets/videos/steering/classify-objects.webp',
      pills: [
        {k: 'Benchmark', v: 'RoboDojo (Bimanual)'},
        {k: 'Conditions', v: 'No Prompt · White · Blue · Red'},
        {k: 'Output', v: 'WAM Future Video + Actions'}
      ]
    },
    {
      key: 'arrange',
      tab: 'Arrange Largest Number',
      accent: 'cyan',
      badge: 'RoboDojo · 2×4 Target Pad Grid',
      title: 'Arrange Largest Number: Precision Steering Across Four Digit Pads',
      desc: 'From identical initial tabletop layouts, pointing Steer-S1 to Pad 0, Pad 1, Pad 2, or Pad 3 yields four distinct, physically grounded future rollouts—precisely routing the grasped tile onto each designated target slot.',
      video: 'assets/videos/steering/arrange-largest-number.mp4',
      poster: 'assets/videos/steering/arrange-largest-number.webp',
      pills: [
        {k: 'Benchmark', v: 'RoboDojo (Precision)'},
        {k: 'Conditions', v: 'Pad 0 · Pad 1 · Pad 2 · Pad 3'},
        {k: 'Control', v: 'Same obs, 4 steered goals'}
      ]
    },
    {
      key: 'bottles',
      tab: 'Pick Bottles',
      accent: 'amber',
      badge: 'RoboTwin 2.0 · 2×3 Object Selection',
      title: 'Pick Dual & Diverse Bottles: Counterfactual Arm & Object Selection',
      desc: 'In multi-object scenes with two bottles side by side, visual guidance cleanly overrides default grasping habits—steering the left or right arm to pick specifically Coke vs. Sprite, or Orange Bottle vs. Blue Bottle.',
      video: 'assets/videos/steering/pick-bottles.mp4',
      poster: 'assets/videos/steering/pick-bottles.webp',
      pills: [
        {k: 'Benchmark', v: 'RoboTwin 2.0'},
        {k: 'Scene 1', v: 'No Prompt · Coke · Sprite'},
        {k: 'Scene 2', v: 'No Prompt · Orange · Blue'}
      ]
    },
    {
      key: 'blocks',
      tab: 'Blocks Ranking RGB',
      accent: 'teal',
      badge: 'RoboTwin 2.0 · 2×4 Color Steering',
      title: 'Blocks Ranking RGB: Controllable Multi-Block Target Selection',
      desc: 'Across randomized Red, Green, and Blue block layouts, Steer-S1 faithfully follows each visual prompt to grasp the designated Blue, Red, or Green block while maintaining tracked box progress in its predicted future video.',
      video: 'assets/videos/steering/blocks-ranking-rgb.mp4',
      poster: 'assets/videos/steering/blocks-ranking-rgb.webp',
      pills: [
        {k: 'Benchmark', v: 'RoboTwin 2.0'},
        {k: 'Conditions', v: 'No Prompt · Blue · Red · Green'},
        {k: 'GPM', v: 'Tracked boxes in future obs'}
      ]
    }
  ],

  // Real-World XTrainer2 Evaluation — 4 Condition Groups & 10 Rollout Clips
  conditionGroups: [
    {
      key: 'showdown',
      name: 'GPT vs Steer-S1',
      tone: 'rose',
      desc: 'Side-by-side Tic-Tac-Toe showdown: Direct VLM control (GPT-6 Astra) vs. Steer-S1 (S2+S1) in real time.'
    },
    {
      key: 'manipulation',
      name: 'Standalone Manipulation',
      tone: 'teal',
      desc: 'Steer-S1 (System 1 only, no spatial guidance) under Clean, Distractor, and Altered Lighting conditions.'
    },
    {
      key: 'reasoning',
      name: 'Embodied Reasoning',
      tone: 'amber',
      desc: 'System 2 reasons over board state or math equations and streams live spatial guidance to System 1.'
    },
    {
      key: 'icl',
      name: 'One-Shot In-Context Learning',
      tone: 'blue',
      desc: 'System 2 watches a single human demo and guides Steer-S1 to generalize under shuffled layouts or novel categories.'
    }
  ],

  rollouts: [
    {
      src: 'assets/videos/real/showdown.mp4?v=14',
      group: 'showdown',
      task: 'GPT as Policy vs. Steer-S1',
      condition: 'Tic-Tac-Toe Head-to-Head',
      badge: '58s Win vs 0/4 Moves',
      desc: 'Direct VLM control fails to grasp after 5+ minutes at 24×; Steer-S1 completes 4/4 moves and wins in 58 seconds.'
    },
    {
      src: 'assets/videos/real/pack-phone.mp4?v=14',
      group: 'manipulation',
      task: 'Pack Phone',
      condition: 'Clean · Altered Lighting',
      badge: '81.7% Progress (S1)',
      desc: 'Bimanual pickup, box placement, and lid closing without guidance; outperforms OpenWAM-α (70.0%) and π0.5 (58.3%).'
    },
    {
      src: 'assets/videos/real/stack-bowls.mp4?v=14',
      group: 'manipulation',
      task: 'Stack Bowls',
      condition: 'Clean · Distractor · Lighting',
      badge: '100% Clean · 77.5% Hard',
      desc: '20/20 clean trials and 31/40 hard trials under distractors and colored lighting, beating OpenWAM-α and π0.5.'
    },
    {
      src: 'assets/videos/real/transfer-pipette.mp4?v=14',
      group: 'manipulation',
      task: 'Transfer Pipette',
      condition: 'Clean · Distractor',
      badge: '80.0% SR (S1)',
      desc: 'Fine-grained precision transfer of a thin pipette into a rack despite visual distractors.'
    },
    {
      src: 'assets/videos/real/flip-switch.mp4?v=14',
      group: 'manipulation',
      task: 'Flip the Switch',
      condition: 'Clean · Distractor · Lighting',
      badge: '65.0% SR (S1)',
      desc: 'Contact-rich power-strip switch actuation illuminating the connected smartphone.'
    },
    {
      src: 'assets/videos/real/ttt-win.mp4?v=14',
      group: 'reasoning',
      task: 'Tic-Tac-Toe · Win',
      condition: 'System 2 + System 1',
      badge: '85% SR (17/20)',
      desc: 'System 2 selects strategic moves from live board observations; Steer-S1 executes accurate piece placement to win 3-in-a-row.'
    },
    {
      src: 'assets/videos/real/ttt-draw.mp4?v=14',
      group: 'reasoning',
      task: 'Tic-Tac-Toe · Draw',
      condition: 'System 2 + System 1',
      badge: 'Zero Illegal Moves',
      desc: 'Full multi-turn defensive rally against a human opponent with zero illegal placements.'
    },
    {
      src: 'assets/videos/real/solve-act.mp4?v=14',
      group: 'reasoning',
      task: 'Solve and Act',
      condition: '48 − 9 = 39 · S2+S1',
      badge: '95% SR (19/20)',
      desc: 'System 2 solves the arithmetic equation on the table and guides Steer-S1 to place the missing digit tile.'
    },
    {
      src: 'assets/videos/real/shuffled-layout.mp4?v=14',
      group: 'icl',
      task: 'Shuffled Layout',
      condition: 'One-Shot Human Demo → Shuffled',
      badge: '100% SR (20/20)',
      desc: 'After a single human demonstration, both objects and boxes are rearranged; Steer-S1 recovers all 3/3 pairings.'
    },
    {
      src: 'assets/videos/real/category-matching.mp4?v=14',
      group: 'icl',
      task: 'Category Matching',
      condition: 'One-Shot Semantic Generalization',
      badge: '90% SR (18/20)',
      desc: 'Identifies novel right-side objects matching the demonstrated semantic categories and sorts 3/3 items into the target box.'
    }
  ],
  firstRollout: 5, // Open directly on Tic-Tac-Toe Win highlight!

  // Real-World Quantitative Charts (Exact paper & video numbers)
  realWorldCharts: {
    manipulation: {
      title: 'Standalone Manipulation (System 1 Only)',
      desc: 'Trained without spatial guidance prompts at inference. Steer-S1 (S1) outperforms both OpenWAM-α and π0.5 on every task under Clean and Hard settings.',
      axis: 'Success rate / Progress (%)',
      deltas: [
        {val: '+11.7', label: 'pp avg vs OpenWAM-α (Clean)'},
        {val: '+20.8', label: 'pp avg vs π0.5 (Clean)'}
      ],
      tasks: ['Pack Phone*', 'Stack Bowls', 'Transfer Pipette', 'Flip Switch'],
      methods: [
        {name: 'π0.5', values: [58.3, 85.0, 60.0, 40.0], tone: 'dim'},
        {name: 'OpenWAM-α', values: [70.0, 90.0, 70.0, 50.0], tone: 'muted'},
        {name: 'Steer-S1 (S1)', values: [81.7, 100.0, 80.0, 65.0], tone: 'ours'}
      ],
      footnote: '*Pack Phone reports normalized task progress (%). On Stack Bowls Hard (distractors & lighting, 40 trials), Steer-S1 achieves 77.5% vs 62.5% (π0.5) and 60.0% (OpenWAM-α).'
    },
    reasoning: {
      title: 'Reasoning & One-Shot In-Context Learning (S2 + S1)',
      desc: 'Pairing a frontier VLM (System 2) with Steer-S1 unlocks high-precision board games, arithmetic manipulation, and one-shot visual imitation where standalone baselines stall.',
      axis: 'Task success rate (%) over 20 trials per task',
      deltas: [
        {val: '92.5%', label: 'mean SR across 4 tasks'},
        {val: '≤25%', label: 'best standalone baseline'}
      ],
      tasks: ['Tic-Tac-Toe', 'Solve & Act', 'Shuffled Layout', 'Category Match'],
      methods: [
        {name: 'Best Baseline (≤)', values: [0.0, 15.0, 25.0, 25.0], tone: 'muted'},
        {name: 'Steer-S1 (S2+S1)', values: [85.0, 95.0, 100.0, 90.0], tone: 'amber'}
      ],
      footnote: 'Tic-Tac-Toe: 17/20 win or draw w/o illegal moves (baselines 0/20). Solve & Act: 19/20 (baselines ≤3/20). Shuffled Layout: 20/20. Category Matching: 18/20 (baselines ≤25%).'
    }
  },

  // Scaling Law (exact numbers from scale_law.pdf / add_vanilla_wam.py)
  scalingLaw: {
    hours: [750, 1500, 3000, 6500],
    labels: ['750h', '1.5K h', '3K h', '6.5K h'],
    steerable: [25, 53, 71, 80],
    vanilla: [28, 29, 34, 39]
  },

  // GPM Analysis (exact vector coordinates extracted from atten.pdf)
  gpmAnalysis: {
    successRate: {raw: 71, gpm: 80},
    attentionLift: {
      tasks: ['Grab roller', 'Rank blocks', 'Open laptop', 'Rotate QR', 'Lift pot', 'Place shoe', 'Move bottle', 'Adjust bottle'],
      raw: [1.100, 1.084, 1.108, 1.054, 1.071, 1.053, 1.032, 1.022],
      gpm: [1.239, 1.232, 1.190, 1.145, 1.132, 1.132, 1.118, 1.088]
    },
    trajError: {
      tasks: ['Rank blocks', 'Place shoe', 'Rotate QR', 'Adjust bottle', 'Move bottle', 'Open laptop'],
      raw: [11.67, 9.90, 5.25, 2.44, 2.42, 2.27],
      gpm: [8.51, 7.29, 4.68, 1.85, 1.61, 1.85]
    }
  },

  citation: `@article{yu2026steers1,
  title   = {Steer-S1: Scaling World-Action Models via Steerability Pretraining},
  author  = {Hanyang Yu and Haitao Lin and Qijin She and Wun Lam Yeung and Yu Liu and
             Yutong Wang and Jingbo Zhang and Zeyu Huang and He Zhang and Zeming Li and Ping Tan},
  journal = {arXiv preprint arXiv:2612.15277},
  year    = {2026}
}`
};
