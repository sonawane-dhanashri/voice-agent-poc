# Voice agent POC

A voice support agent for travel companies, in English and Hindi, built on Pipecat. A traveller
calls and asks about a booking or the company's policies. Booking facts come only from a lookup in
the booking system, policy answers only from retrieval over the company's policy documents, and
every number is checked in code against those sources before it is spoken. When the agent cannot
answer safely it says so and hands off to a human. One deployment serves two fictional companies,
with their bookings and policies kept apart.

## How a call flows

```
browser mic (WebRTC)
  ▼ speech to text       Deepgram Nova-3
  ▼ turn detection       Silero VAD + Smart Turn
  ▼ reply language       detects the caller's language and instructs the model
  ▼ language model       Groq, with Gemini as fallback
  │   ├─ lookup_booking      booking system (HTTP, per tenant)
  │   ├─ search_policies     hybrid search in Qdrant (per tenant)
  │   └─ transfer_to_human   handoff record
  ▼ numeric check        each number must appear in a trusted source
  ▼ speech normaliser    numbers, dates and times into spoken form
  ▼ text to speech       Deepgram Flux
speaker
```

Every stage streams to the next, so audio starts while the model is still writing the reply.

## Project layout

```
config/
  app.yaml           Models, voices, thresholds, timeouts.
  tenants.yaml       Companies served and their booking reference formats.
  prompts/           System prompt and greeting.
data/                Sample bookings and policy documents, per tenant.
docs/
  decisions.md       Design decisions and their trade-offs.
  roadmap.md         Known issues and planned changes.
evals/               Retrieval gold set, conversation scenarios, spoken calls.
src/voice_agent/
  config/            Typed settings and the tenant registry.
  booking/           Booking model, reference handling, HTTP client.
  booking/service/   Mock booking system (separate process).
  knowledge/         Chunking, embeddings, Qdrant index, retriever, ingest.
  guardrails/        Numeric grounding check and its pipeline stage.
  speech/            Language detection and the speech normaliser.
  agent/             Prompts, tools, providers, failover and the pipeline (bot.py).
  observability/     Per-call event log and the latency report.
  evals/             Retrieval and conversation evaluations, spoken-call helpers.
tests/               Unit and integration tests, mirroring src.
```

## Setup

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
make install
cp .env.example .env
```

## Configuration

Keys in `.env` for the default configuration:

| Variable | Used for |
|---|---|
| `DEEPGRAM_API_KEY` | Speech to text and text to speech |
| `GROQ_API_KEY` | Primary language models |
| `GOOGLE_API_KEY` | Fallback language model (Gemini) |
| `BOOKING_API_KEY` | Agent-to-booking-system auth; any long random string |

Everything else is in `config/app.yaml`. Its `tts` block lists the voice alternatives: Kokoro
(local, no key; `make kokoro-models` downloads the model), Sarvam and Azure, each with its own keys.

## Run

Three terminals, from the project root:

```bash
make infra-up && make ingest    # start Qdrant and index the policies (once)
make booking-service            # mock booking system
make agent                      # the voice agent
```

Open http://localhost:7860, allow the microphone and connect. Wired earphones stop the agent
hearing its own voice. `APP__TENANCY__DEFAULT_TENANT_ID=bluewave-holidays make agent` takes calls
as the other company.

Sample bookings (dates are relative to today):

| Reference | Surname | Company | Case |
|---|---|---|---|
| SK-48213 | Sharma | Skyline Travels | Confirmed, refundable, check-in in 3 days |
| SK-50977 | Mehta | Skyline Travels | Non-refundable |
| SK-61340 | Kulkarni | Skyline Travels | On request; must not be called confirmed |
| SK-39005 | Verma | Skyline Travels | Already cancelled |
| BW-770152 | Iyer | BlueWave Holidays | Other company, other policies |

## Tests and evaluations

| Command | What it does |
|---|---|
| `make check` | Lint, type check and unit tests. |
| `make test-integration` | Retrieval tests with the real embedding model. |
| `make eval` | Scores retrieval against the gold set. No keys needed. |
| `make eval-conversations` | Scripted text conversations against the live model. Needs keys and services. |
| `make spoken-calls` | A scripted caller phones the running agent, in English then Hindi. |
| `make latency-report` | Median and p95 latency per stage, from `var/turns.jsonl`. |

## Results

- Retrieval, 48 gold questions (40 answerable, 8 not covered), raw caller wording: the right
  section is in the top 3 for 96% of English, 88% of Hindi and 60% of romanised Hindi questions.
- Latency, 58 turns of live test calls: median 1.57 s from the caller stopping to the agent's
  first sound, 95th percentile 4.76 s. The tail was turn detection waiting up to 2.8 s; that wait
  is now capped at 1.5 s and has not been re-measured.
- 247 unit tests pass.

## Known limitations

- Turn detection sometimes splits a sentence into two turns or waits too long. The spoken calls
  do not cover turn-taking, so audio behaviour is verified by a person on a call.
- Without earphones the agent can hear its own voice and interrupt itself.
- One large prompt carries every rule. Fallback models follow it less closely, and its size makes
  Groq's free-tier rate limit easy to hit.
- Retrieval refuses clearly unrelated questions but not all near-topic ones.
- The numeric check does not catch a right number on the wrong fact, or numbers written as words.
- The handoff writes a record; it does not transfer a call.
- Browser only. Call logs contain what the caller said and are not redacted.

`docs/decisions.md` records why the system is built this way. `docs/roadmap.md` lists the cause of
each limitation and the planned change.
