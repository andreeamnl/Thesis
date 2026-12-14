# Offline check

Run on 2026-12-14 18:46, m04_ong_voluntari.wav, pipeline exit code 0,
3.6 min. Wi-Fi: Wi-Fi Power (en0): Off. Hugging Face offline mode forced.

**Connections leaving the machine: 0**

| First seen | Process | Remote address | |
|---|---|---|---|
| 18:42:38 | Ollama | (listening) | local |
| 18:42:38 | ollama | (listening) | local |
| 18:44:40 | ollama | 127.0.0.1:60228 | local |
| 18:44:40 | Python | 127.0.0.1:11434 | local |
| 18:44:41 | ollama | 127.0.0.1:60229 | local |
| 18:44:41 | ollama | 127.0.0.1:60235 | local |
| 18:45:46 | ollama | (listening) | local |
| 18:45:46 | ollama | 127.0.0.1:60243 | local |

Method: `lsof -i` polled every 0.2 s over the pipeline's process tree and Ollama
(scripts/offline_check.py). 127.0.0.1 / ::1 is the pipeline talking to the local Ollama server.
