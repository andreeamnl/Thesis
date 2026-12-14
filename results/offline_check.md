# Offline check

Run on 2026-12-14 14:19, m01_scoala_consiliu.wav, pipeline exit code 0,
5.8 min. Wi-Fi: Wi-Fi Power (en0): On. Hugging Face offline mode forced.

**Connections leaving the machine: 0**

| First seen | Process | Remote address | |
|---|---|---|---|
| 14:14:12 | Ollama | (listening) | local |
| 14:14:12 | ollama | (listening) | local |
| 14:17:58 | ollama | 127.0.0.1:59520 | local |
| 14:17:58 | Python | 127.0.0.1:11434 | local |
| 14:17:59 | ollama | (listening) | local |
| 14:17:59 | ollama | 127.0.0.1:59528 | local |
| 14:19:30 | ollama | 127.0.0.1:59531 | local |
| 14:19:30 | ollama | 127.0.0.1:59539 | local |

Method: `lsof -i` polled every 0.2 s over the pipeline's process tree and Ollama
(scripts/offline_check.py). 127.0.0.1 / ::1 is the pipeline talking to the local Ollama server.
