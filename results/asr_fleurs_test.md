# Whisper on FLEURS Romanian (test split)

MacBook Air M1, 8 GB, mlx-whisper, one clip at a time. RTF = processing time / audio time.

| Setup | Model | Language | Prompt | Clips | WER % | CER % | WER no diacritics % | RTF | Peak MLX GB | Detected ro % |
|---|---|---|---|---|---|---|---|---|---|---|
| small | whisper-small-mlx | ro | no | 883 | 33.53 | 9.54 | 29.44 | 0.113 | 1.15 | 100.0 |
| medium | whisper-medium-mlx | ro | no | 883 | 23.76 | 6.49 | 16.04 | 0.207 | 2.08 | 100.0 |
| large-v3 | whisper-large-v3-mlx | ro | no | 883 | 9.06 | 2.68 | 7.83 | 0.396 | 3.37 | 100.0 |
| turbo | whisper-large-v3-turbo | ro | no | 883 | 10.47 | 3.03 | 8.67 | 0.246 | 2.0 | 100.0 |
| turbo-auto | whisper-large-v3-turbo | auto | no | 883 | 10.53 | 3.1 | 8.73 | 0.369 | 2.0 | 99.9 |
| turbo-prompt | whisper-large-v3-turbo | ro | yes | 883 | 8.95 | 2.68 | 8.62 | 0.235 | 2.0 | 100.0 |
| ft-moldovan | whisper-turbo-moldovan-mlx | ro | no | 883 | 12.24 | 4.07 | 11.98 | 3.076 | 2.0 | 100.0 |
| ft-moldovan-prompt | whisper-turbo-moldovan-mlx | ro | yes | 883 | 12.41 | 4.15 | 12.15 | 0.348 | 2.0 | 100.0 |
