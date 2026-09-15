# AGENTS.md

Three standalone terminal chatbots that show LaunchDarkly AI Configs being layered onto a plain LLM loop. Each file is complete on its own and the three are meant to be read as a progression, so a change to shared behaviour is usually three edits. Upstream is `launchdarkly-labs/simple-chatbot`.

| File | Adds |
|---|---|
| `simple_chatbot.py` | Provider loop only: picks Anthropic → OpenAI → Gemini by whichever API key is set. No LaunchDarkly. |
| `simple_chatbot_with_targeting.py` | `LDAIClient.completion_config()` with a user context (`persona` attribute: `business`, `creative`, or unset); model, provider, prompt, and parameters come from the config. |
| `simple_chatbot_with_targeting_and_tracking.py` | Same, plus `tracker.track_duration_of`, `track_tokens`, `track_success`, and `track_openai_metrics` so the LaunchDarkly dashboard shows usage. |

## Setup and commands

- `pip install -r requirements.txt` (Python 3, no lockfile, no venv convention).
- `.env`: at least one of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`; the LaunchDarkly versions also read `LD_SDK_KEY` and `LAUNCHDARKLY_AGENT_CONFIG_KEY` (defaults to `default-config`).
- Run: `python <file>.py`; `--personas` on the two LaunchDarkly versions opens a persona menu that rebuilds the context between chats.
- No tests. Verify by running the changed file: with `LD_SDK_KEY` set, the banner should name the served model and provider; with `LD_SDK_KEY=""` it must still chat using the in-file fallback from `_get_fallback_config()`, which picks a provider and model from whichever API key is present.

## Conventions

- Keep each file self-contained: no shared module, no imports between the three. The point of the repo is that each file can be copied into a tutorial.
- Provider dispatch keys off `config.provider.name` (`anthropic`, `openai`, `google`); a new provider needs a `send_message` client class, a branch in `_get_fallback_config()`, and its API key added in each file.
- `_get_fallback_config()` is the only place model names are hardcoded; LaunchDarkly's served config should always win when the SDK initialises.
