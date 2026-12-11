# Whisper on FLEURS Romanian (test split)

MacBook Air M1, 8 GB, mlx-whisper, one clip at a time. RTF = processing time / audio time.

| Setup | Model | Language | Prompt | Clips | WER % | CER % | WER no diacritics % | RTF | Peak MLX GB | Detected ro % |
|---|---|---|---|---|---|---|---|---|---|---|
| small | whisper-small-mlx | ro | no | 20 | 39.57 | 10.76 | 38.21 | 1.273 | 1.14 | 100.0 |
| turbo | whisper-large-v3-turbo | ro | no | 20 | 14.09 | 3.44 | 12.2 | 0.242 | 1.99 | 100.0 |
| turbo-auto | whisper-large-v3-turbo | auto | no | 20 | 14.09 | 3.44 | 12.2 | 0.431 | 1.99 | 100.0 |
| turbo-prompt | whisper-large-v3-turbo | ro | yes | 20 | 11.38 | 2.93 | 11.38 | 0.236 | 1.99 | 100.0 |
