# Roadmap

Known issues and the changes planned to fix them. None of the planned changes is built yet, except
the parts of the spoken test harness noted under P1. Sources:

- Dograh source (`github.com/dograh-hq/dograh`, commit `1ffeab6`); `api/...` paths refer to it.
- Pipecat 1.17.0 as installed, read from source and followed where older documentation disagrees.
- Call logs from five live test calls (`var/turns.jsonl`, `var/agent.log`).

## 1. Known issues

| # | Seen in live test calls | Root cause |
|---|---|---|
| 1 | Replies in the wrong language, invented answers, "the agent is on the line", a booking reference requested on a policy question | One prompt of roughly 1,500 tokens (estimated from its length) carries every rule. Rules compete, and weaker models drop more of them. |
| 2 | Every Groq model rate-limited mid-call; 12 model switches in a 6-minute call | A turn with a tool sends the prompt twice (an estimated 4,500 tokens) against the 7,000 input tokens a minute that Groq's error message reports for the free tier. |
| 3 | Sentences split into two turns; 3-second waits; the same reply spoken three times | Turn detection ran on defaults and then on settings changed without a spoken test. |
| 4 | The agent interrupted itself on its own echo ("जी" heard as "G.") | Any sound starts a caller turn, even while the agent is speaking. |
| 5 | Silence during booking lookups | Nothing is said while a tool runs. |
| 6 | The booking reference requested repeatedly | No limit on repeated failures. |
| 7 | "Kulkarni" transcribed as "cool करनी" | Names are not given to the recogniser as hints. |
| 8 | A change to audio behaviour reached callers untested | The spoken calls (`make spoken-calls`) do not cover turn-taking. |

Issues 1 and 2 share a cause, as do 3 and 4. Issue 8 is why 3 got worse.

## 2. Planned changes

### P1. Spoken regression tests first

- **Decision.** Use Pipecat's eval harness (`pipecat.evals`) to speak scripted caller lines to the
  running agent and assert on events: `function_call`, `llm_response` text (`text_contains`,
  `text_excludes`) and `within_ms`. Wording is judged by Groq `gpt-oss-20b` through a factory.
- **Why.** It is the only way to verify turn-taking without a person on a call. A synthetic voice
  is clean audio, so it tests turn-taking logic, not accents, noise or echo.
- **Built so far.** The `eval` transport, a caller-voice factory and two scripted calls.
- **Source.** Pipecat. Dograh's `evals/` folder is a speech-recognition benchmark and its pipeline
  tests use mock services.

### P2. The speech recogniser owns turn boundaries

- **Decision.** Move speech to text from Deepgram Nova-3 to Deepgram Flux (`flux-general-multi`,
  language hints English and Hindi) and let it decide when a turn starts and ends. Remove the
  local turn strategies and the `smart_turn.max_silence_seconds: 1.5` cap. Take the reply language
  from the recogniser, keeping script-based detection as the fallback.
- **Settings.** `eot_threshold=0.7`, `eot_timeout_ms=3000`, eager end-of-turn off (Dograh's
  production values, `service_factory.py:657-662`). VAD stays for latency measurement only.
- **Why.** Pipecat's Flux service warns that a local detector alongside it "would trigger a second
  inference for the same turn", which is the repeated-reply bug. Dograh uses external turn
  strategies for Flux and keeps local voice detection out "so it cannot interrupt before the
  provider confirms speech" (`api/services/pipecat/run_pipeline.py:234-248`).
- **Risk.** Pipecat maps Hindi for this model and Dograh lists it, but Deepgram's own pages did not
  confirm Hindi when checked, so it is measured first. The fallback is Dograh's non-Flux default:
  Nova-3, a speech-timeout stop strategy, a two-word minimum to interrupt and "all must agree" VAD.
- **Also.** Turn off the "please repeat" reply to a wordless sound
  (`EmptyUserTurnConfig(interrupted_prompt=None)`). Mute caller input during a tool call
  (`FunctionCallUserMuteStrategy`), as Dograh does. Pass tenant surnames and reference prefixes as keyterms.

### P3. A step graph replaces the single prompt

- **Decision.** Use Pipecat Flows (`pipecat.flows`, already installed) in place of
  `config/prompts/support_agent.md`. Each step has a short instruction and only the tools that fit,
  plus `transfer_to_human`. A shared persona of at most about 150 words carries tone and fixed rules.

| Step | Job | Tools | Leaves when |
|---|---|---|---|
| `assist` | Answer policy questions | `search_policies`, `needs_booking` | caller asks about their own booking |
| `identify_booking` | Collect reference and surname, look up | `lookup_booking` | found, or 2 failed lookups |
| `booking_help` | Answer about the verified booking | `search_policies`, `other_booking` | caller asks about a different booking |
| `handoff` | Record the handoff | none | end of the agent's part |

- **Rules.** Code decides the transitions it can: `found` moves to `booking_help`, two failed
  lookups move to `handoff`. Tools are marked `cancel_on_interruption=True`; under the Flows default
  a result can arrive after the caller speaks and trigger a second reply.
- **Pipecat gap.** Flows sends a step's instruction to the active model only, so the failover
  controller must re-send the current step's instruction and tools when it switches.
- **Target.** Tokens per request from an estimated 2,050 to under 900, measured.

### P4. Fewer language models, on a paid tier

- **Decision.** Use Groq's Developer tier: a reported 250,000 tokens a minute against 8,000 free,
  and `gpt-oss-120b` at about $0.15 per million input tokens (third-party figures, to be confirmed
  on Groq's console). Keep two candidates, a primary and a fallback on a different provider. Pick
  the primary from three runs of every conversation scenario per candidate (`qwen3.8-27b`,
  `gpt-oss-120b`): higher pass rate, then lower first-token time.
- **Failover.** Change the deadline from 2.0 to 1.5 s; Dograh races a backup model after 1.5
  seconds without output (`api/schemas/llm_fallback.py:12-14`). Add a hard stop: no audio 20 s
  after the caller finished means an apology and a handoff, never a replay of the turn.

### P5. Speech covers tool waits

- **Decision.** Each tool gets a short spoken line, in the caller's language, played only if the
  tool has not returned after 1.2 s, cancelled when the result arrives and kept out of the history.
  Lookups and policy search return in 20 to 100 ms, so a line on every call would add noise.
- **Source.** Dograh: delayed per-tool lines, "never read a backlog" (`api/services/workflow/tool_messages.py:97-120`).

### P6. Context summarisation and a call record

- **Decision.** Turn on Pipecat's context summarisation above 4,000 history tokens, keeping the
  last 4 messages verbatim, on a separate model handle (`gpt-oss-20b`) so it never queues ahead of
  a reply. At call end a background task on that handle writes one JSON record to the call log
  (intent, booking reference, resolved, handed off, languages, two-line summary), awaited up to 15 s.
- **Source.** 4,000 is Dograh's target (`pipecat_engine_context_summarizer.py:40-44`). The separate handle is a local choice.

### P7. Calls cannot hang or run forever

- **Decision.** After 10 s of caller silence, ask whether the caller is still there; after a second
  silence, say goodbye and end. Maximum call length 300 s by default, configurable. The tool
  timeout stays above the booking client's timeout (6 s over 3 s today).
- **Source.** Dograh's values (`pipecat_engine_callbacks.py:31-46`, `workflow_configurations.py:19-23`).

## 3. Order of work

Each step ends with `make check` passing and its own acceptance check. Steps 1 to 4 address every
issue in section 1 except the silence during lookups.

| Step | Work | Acceptance check |
|---|---|---|
| 1 | Finish the spoken tests (P1): 8 audio scenarios in English and Hindi covering greeting, policy question, spelled reference, interruption, mid-sentence pause, one-word "ok" over the agent, wrong surname and handoff. | Runs unattended and reproduces the mid-sentence-pause failure on the current code. |
| 2 | Baseline from step 1: split turns, replies per caller turn, p50 and p95 time to first audio, per language. | Numbers recorded in `docs/decisions.md` before anything changes. |
| 3 | Turn detection (P2). | One reply per caller turn, zero split turns, "ok" does not interrupt. Hindi transcribed at least as well as Nova-3 on the same audio, or the fallback is taken. |
| 4 | Step graph (P3). | Conversation scenarios pass 3 of 3 runs. Tokens per request under 900. Two failed lookups end in a handoff. |
| 5 | Model choice and failover deadline (P4). | Pass rate and first-token time recorded per model; primary chosen from them. |
| 6 | Delayed tool line (P5), idle and maximum-length handling (P7). | With an artificially slow booking service the line is heard; with a fast one it is not. |
| 7 | Context summarisation and call record (P6). | A 25-turn scripted call stays under 4,000 history tokens. Every call log ends with one `call_summary` event. |
| 8 | One human call per language; update `docs/decisions.md` and the README with before-and-after numbers. | Voice and pacing confirmed by ear. |

## 4. Out of scope

Phone-line transport and 8 kHz audio, answering-machine detection, noise suppression and echo
cancellation beyond what the browser does, per-step model selection, tracing to an external
platform, load testing, and redaction of personal data in call logs.
