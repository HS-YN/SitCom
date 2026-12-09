# Datasets

Select `default` for annotations or `original_audio` to listen on Hugging Face.

| Dataset | Public contents |
| --- | --- |
| [SitCom-MPSD](https://huggingface.co/datasets/yhytoto12/SitCom-MPSD) | Scripts from 3,000 conversations and original synthesized utterances and backchannels |
| [SitCom-Syn](https://huggingface.co/datasets/yhytoto12/SitCom-Syn) | 27,000 render configurations and binaural stage recordings; join to MPSD on `script_id` |
| [SitCom-Bench](https://huggingface.co/datasets/yhytoto12/SitCom-Bench) | 2,085 general and 2,088 in-the-moment questions; audio for SitCom, AMI and EasyCom clips. EgoCom is annotations only. |

## Working with the data

- The original synthetic recordings are organized by stage, not fixed 90 s training crops.
  Each stage has its own clock; different listeners are alternative views.
- Identify records by split, cast, conversation, run, timing variant, stage and
  listener. Short conversation IDs alone are not unique.
- Keep all stages and listener views of a conversation in the same split.
  The `validation` split corresponds to source `dev`.
- Sitformer expects 16 kHz stereo. Resample both channels together without
  downmixing or altering timestamps.
- Keep benchmark clips and question-time boundaries unchanged. Benchmark data
  is separate from training data.

Real EasyCom, EgoCom and AMI recordings are subject to their source licenses.
The four HATS meshes are included in GitHub; scene scans, HRTFs and noise banks are not.

See [benchmark evaluation](../bench/README.md) and [simulation](../simulate/README.md).
