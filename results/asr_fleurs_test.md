# Whisper on FLEURS Romanian (test split)

MacBook Air M1, 8 GB, mlx-whisper, one clip at a time. RTF = processing time / audio time.

| Setup | Model | Language | Prompt | Clips | WER % | CER % | WER no diacritics % | RTF | Peak MLX GB | Detected ro % |
|---|---|---|---|---|---|---|---|---|---|---|
| small | whisper-small-mlx | ro | no | 883 | 34.39 | 9.88 | 30.22 | 0.113 | 1.15 | 100.0 |
| medium | whisper-medium-mlx | ro | no | 883 | 24.45 | 6.8 | 16.57 | 0.207 | 2.08 | 100.0 |
| large-v3 | whisper-large-v3-mlx | ro | no | 883 | 9.46 | 2.98 | 8.19 | 0.396 | 3.37 | 100.0 |
| turbo | whisper-large-v3-turbo | ro | no | 883 | 10.94 | 3.35 | 9.1 | 0.246 | 2.0 | 100.0 |
| turbo-auto | whisper-large-v3-turbo | auto | no | 883 | 11.0 | 3.42 | 9.17 | 0.369 | 2.0 | 99.9 |
| turbo-prompt | whisper-large-v3-turbo | ro | yes | 883 | 9.36 | 2.99 | 9.02 | 0.235 | 2.0 | 100.0 |
