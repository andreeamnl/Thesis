# Offline check

Run on 2026-12-14 10:26, m01_scoala_consiliu.wav, pipeline exit code 0,
8.4 min. Wi-Fi: Wi-Fi Power (en0): On. Hugging Face offline mode forced.

**Connections leaving the machine: 1**

| First seen | Process | Remote address | |
|---|---|---|---|
| 10:17:58 | Ollama | (listening) | local |
| 10:17:58 | ollama | (listening) | local |
| 10:18:35 | Python | 13.38.166.248:443 | **outside** |
| 10:23:31 | ollama | 127.0.0.1:59137 | local |
| 10:23:31 | Python | 127.0.0.1:11434 | local |
| 10:23:32 | ollama | 127.0.0.1:59138 | local |
| 10:23:32 | ollama | 127.0.0.1:59146 | local |
| 10:23:37 | ollama | 127.0.0.1:59147 | local |
| 10:25:40 | ollama | 127.0.0.1:59148 | local |
| 10:25:40 | ollama | 127.0.0.1:59157 | local |

Method: `lsof -i` polled every 0.2 s over the pipeline's process tree and Ollama
(scripts/offline_check.py). 127.0.0.1 / ::1 is the pipeline talking to the local Ollama server.
