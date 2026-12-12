# Results by size and method

A = standard size (512), B = reduced size unchanged, C = reduced size after the method.
Errors in mm on 12 limb joints. Recovery = share of the error added by reducing that the method removes.
With more than one seed: mean ± standard deviation over seeds.


## Test frames (2,000)

| Size | Method | Seeds | A PA | B PA | C PA | PA recovered | A MPJPE | B MPJPE | C MPJPE | MPJPE recovered |
|---|---|---|---|---|---|---|---|---|---|---|
| 384 | Head only, gradient training (proposal method) | 1 | 41.9 | 42.1 | 42.6 | -268.6% | 61.2 | 62.0 | 62.2 | -29.0% |
| 320 | Head only, gradient training (proposal method) | 1 | 41.9 | 43.2 | 44.2 | -77.4% | 61.2 | 64.2 | 64.3 | -2.8% |
| 256 | Feature edit after encoder, small network (extra layers) | 1 | 41.9 | 45.6 | 46.8 | -31.7% | 61.2 | 68.2 | 67.2 | 14.2% |
| 256 | Head only, gradient training (proposal method) | 3 | 41.9 | 45.6 | 46.7 ± 0.2 | -28.3 ± 5.1% | 61.2 | 68.2 | 67.0 ± 0.2 | 17.0 ± 2.2% |
| 256 | Feature edit after encoder, linear (extra layer) | 1 | 41.9 | 45.6 | 47.1 | -39.2% | 61.2 | 68.2 | 66.9 | 18.0% |
| 256 | Encoder LoRA r16, pose-output distillation (final method) | 3 | 41.9 | 45.6 | 44.5 ± 0.1 | 30.3 ± 1.9% | 61.2 | 68.2 | 63.8 ± 0.1 | 62.3 ± 0.8% |
| 256 | Encoder LoRA r16, feature distillation | 3 | 41.9 | 45.6 | 45.0 ± 0.0 | 17.3 ± 0.8% | 61.2 | 68.2 | 64.8 ± 0.0 | 48.9 ± 0.7% |
| 256 | Head only, closed-form edit | 1 | 41.9 | 45.6 | 46.7 | -30.7% | 61.2 | 68.2 | 68.1 | 0.4% |
| 224 | Head only, gradient training (proposal method) | 3 | 41.9 | 48.7 | 48.6 ± 0.3 | 2.0 ± 5.1% | 61.2 | 72.7 | 68.8 ± 0.1 | 33.7 ± 1.2% |
| 224 | Encoder LoRA r16, pose-output distillation (final method) | 3 | 41.9 | 48.7 | 45.8 ± 0.0 | 43.1 ± 0.5% | 61.2 | 72.7 | 65.0 ± 0.2 | 66.9 ± 2.0% |
| 224 | Encoder LoRA r16, feature distillation | 1 | 41.9 | 48.7 | 50.2 | -22.1% | 61.2 | 72.7 | 69.1 | 31.2% |

## Validation frames (1,000)

| Size | Method | Seeds | A PA | B PA | C PA | PA recovered | A MPJPE | B MPJPE | C MPJPE | MPJPE recovered |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | Encoder LoRA r16, feature distillation (step 3 control) | 1 | 34.4 | 39.6 | 39.1 | 11.0% | 52.4 | 61.5 | 57.9 | 39.5% |
| 256 | Encoder LoRA r16, feature + aligned-pose distillation | 1 | 34.4 | 39.6 | 37.2 | 47.2% | 52.4 | 61.5 | 55.2 | 69.3% |
| 256 | Encoder LoRA r16, feature + pose-output distillation | 1 | 34.4 | 39.6 | 37.3 | 43.7% | 52.4 | 61.5 | 55.8 | 62.1% |
| 256 | Encoder LoRA r16, pose-output distillation (final method) | 3 | 34.4 | 39.6 | 36.9 ± 0.1 | 53.0 ± 1.2% | 52.4 | 61.5 | 55.2 ± 0.0 | 69.2 ± 0.5% |
| 256 | Encoder LoRA r16, pose-output distillation, 12,000 frames | 1 | 34.4 | 39.6 | 36.8 | 54.7% | 52.4 | 61.5 | 55.2 | 68.9% |
| 256 | Encoder LoRA r16, pose-output + pose-token distillation | 1 | 34.4 | 39.6 | 36.9 | 51.4% | 52.4 | 61.5 | 55.2 | 68.9% |
| 256 | Encoder LoRA r16, feature distillation | 3 | 34.4 | 39.6 | 39.4 ± 0.0 | 5.1 ± 0.7% | 52.4 | 61.5 | 58.5 ± 0.0 | 32.5 ± 0.4% |
| 256 | Encoder LoRA r64, feature distillation | 1 | 34.4 | 39.6 | 39.6 | -0.0% | 52.4 | 61.5 | 58.3 | 34.5% |
| 224 | Encoder LoRA r16, pose-output distillation (final method) | 3 | 34.4 | 43.3 | 38.6 ± 0.1 | 53.3 ± 1.2% | 52.4 | 66.6 | 57.0 ± 0.2 | 67.2 ± 1.7% |
| 224 | Encoder LoRA r16, feature distillation | 1 | 34.4 | 43.3 | 46.4 | -35.4% | 52.4 | 66.6 | 64.1 | 17.1% |
