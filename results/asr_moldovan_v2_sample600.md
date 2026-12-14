# Whisper on the Moldovan dialectal speech corpus v2 (random sample, speakers unseen by the fine-tuned model)

MacBook Air M1, 8 GB, mlx-whisper, one clip at a time. RTF = processing time / audio time.

| Setup | Model | Language | Prompt | Clips | WER % | CER % | WER no diacritics % | RTF | Peak MLX GB | Detected ro % |
|---|---|---|---|---|---|---|---|---|---|---|
| turbo | whisper-large-v3-turbo | ro | no | 600 | 40.35 | 16.51 | 38.71 | 0.552 | 2.0 | 100.0 |
| turbo-prompt | whisper-large-v3-turbo | ro | yes | 600 | 50.05 | 21.95 | 48.57 | 0.657 | 2.0 | 100.0 |
| ft-moldovan | whisper-turbo-moldovan-mlx | ro | no | 600 | 21.64 | 11.0 | 20.64 | 0.462 | 2.0 | 100.0 |
| ft-moldovan-prompt | whisper-turbo-moldovan-mlx | ro | yes | 600 | 22.12 | 11.35 | 21.2 | 0.471 | 2.0 | 100.0 |

600 random clips (seed 0) from 3 of the 15 shards of FraPiz/moldovan-dialectal-romanian-speech-corpus-v2
(citizens of the Republic of Moldova; not used to train the fine-tuned model, which saw corpus 1 only).
Numbers are spelled out on both sides before scoring (meetdoc/metrics.py).

- The fine-tuned model (Bumbu et al., Guguță project; whisper-large-v3-turbo fine-tuned on 70 h of
  Moldovan lessons) halves the error on unseen Moldovan speakers: 40.4% -> 21.6% WER.
- The diacritics prompt that helps on FLEURS hurts the plain model here (40.4% -> 50.1%): on hard
  audio it seems to push the decoder into wrong or looping text. It makes no difference to the
  fine-tuned model.
- About 1 in 5 clips fails almost completely with the plain model; some references do not match
  their audio (alignment errors in the corpus), which inflates every setup's WER equally.
