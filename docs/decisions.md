# Design decisions

A numbered log of what was decided, why, and what was given up. Each entry names the files that
implement it. Planned changes are in `roadmap.md`.

## 1. RAG for policies, tool calls for bookings

- **Where.** `src/voice_agent/agent/tools.py`
- **Decision.** Policy questions are answered by retrieval over policy documents. Booking facts
  come only from a lookup in the booking system.
- **Why.** Vector search returns the most similar text. That suits policies and is unsafe for
  facts: the nearest match to SK-48213 could be SK-48231.
- **Trade-off.** Two code paths instead of one.

## 2. YAML for behaviour, environment for secrets

- **Where.** `src/voice_agent/config/settings.py`, `config/app.yaml`, `.env.example`
- **Decision.** Every tunable value is in `config/app.yaml`; API keys are in a git-ignored `.env`.
  Both are parsed into typed objects and validated at startup.
- **Why.** A typo or missing key fails at startup, not mid-call. Unknown keys are errors
  (`extra="forbid"`). Secrets are `SecretStr` and stay out of logs. Each provider has its own
  config model, so a provider swap is a type-checked YAML edit.
- **Trade-off.** Fields have no in-code defaults, so the YAML file must be complete.

## 3. The booking system is a separate service

- **Where.** `src/voice_agent/booking/`, `data/bookings.json`
- **Decision.** The mock booking system runs as its own process behind HTTP, and the agent reaches
  it only through `BookingClient`. Seed bookings store dates as offsets from today.
- **Why.** In production the booking system belongs to the customer and sits behind a network, so
  timeouts, retries and outages are real, tested code paths. Relative dates keep the seed data
  current; tests pass in a fixed "today".
- **Trade-off.** One more process to start.

## 4. Tools return outcomes, and "not found" is not "could not check"

- **Where.** `src/voice_agent/booking/client.py`, `src/voice_agent/agent/tools.py`
- **Decision.** Every tool returns a dictionary with a `status`: `found`, `not_found`,
  `invalid_reference`, `no_relevant_policy`, `unavailable` or `transfer_started`. An unreachable
  booking system, a tool timeout and an unexpected error all become `unavailable`.
- **Why.** If an outage were reported as "not found", the agent would tell a traveller the booking
  does not exist. With separate statuses it says it cannot check and offers a human.
- **Detail.** Only connection failures and 5xx responses are retried, immediately, because the
  caller is waiting in silence. The surname is kept out of the event log.

## 5. Caller verification without leaking information

- **Where.** `src/voice_agent/booking/service/repository.py`
- **Decision.** A lookup needs the booking reference and the guest's surname. A wrong surname
  returns the same response as a reference that does not exist.
- **Why.** If the two cases differed, valid references could be found by guessing.
- **Trade-off.** A misheard surname gets "not found"; the agent asks for both again.

## 6. Tenant isolation is enforced at every layer

- **Where.** `repository.py`, `client.py`, `src/voice_agent/knowledge/index.py`
- **Decision.** The booking service searches only inside the requesting tenant, and the client
  rejects a booking from any other tenant. All tenants share one Qdrant collection; the tenant
  filter is applied to the dense search, the keyword search and the fused query.
- **Why.** A filter on the outer query alone does not constrain what the prefetches read. Tests
  give both tenants a near-identical section and assert that each sees only its own.
- **Trade-off.** A shared collection relies on the filter, hence the tests.

## 7. Spoken references are normalised before use

- **Where.** `src/voice_agent/booking/reference.py`, `config/tenants.yaml`
- **Decision.** "S K 4 8 2 1 3", "sk-48213" and "SK.48213" all become `SK48213` before validation
  and lookup. Each tenant's reference format is a pattern.
- **Why.** Speech recognition output is inconsistent. One normalisation step stops formatting from
  causing false "not found" answers, and checking the shape first avoids a network call on an
  obvious mishearing.

## 8. Policies are chunked by section

- **Where.** `src/voice_agent/knowledge/chunking.py`
- **Decision.** Each `##` section is one chunk, split further only when very long and only between
  paragraphs. Document and section titles are prefixed to the embedded text.
- **Why.** A section answers one question. Fixed-size chunks can separate a charge from the
  condition that triggers it. The titles matter because a body such as "It is subject to
  availability" does not name its subject.
- **Trade-off.** Uneven chunk sizes, and documents must follow the heading structure. Malformed
  documents are rejected at ingest.

## 9. Hybrid search with local embedding models

- **Where.** `src/voice_agent/knowledge/index.py`, `embeddings.py`
- **Decision.** Each query runs a dense search with a multilingual model and a sparse BM25 search,
  merged with reciprocal rank fusion. Both models are small ONNX files run locally through
  FastEmbed, in a worker thread.
- **Why.** Dense search handles paraphrase and Hindi questions against English text. BM25 protects
  exact terms such as "GST invoice". Rank fusion needs no score calibration. Local models add no
  network round trip, rate limit or per-query cost: a query takes about 11 ms on a 4-core laptop
  with no GPU.
- **Trade-off.** No reranker, which would add 100 ms or more per turn. A larger hosted embedding
  model would be more accurate; `Embedder` allows the swap.

## 10. Retrieval returns nothing below a confidence threshold

- **Where.** `src/voice_agent/knowledge/retriever.py`, `config/app.yaml` (`retrieval`)
- **Decision.** If the best dense similarity is below 0.30, the retriever returns no text and
  marks the result as not confident.
- **Why.** A search always returns its nearest matches. Withholding loosely related text leaves
  "I don't have that information" as the only answer. The threshold was measured: relevant
  questions scored 0.34 to 0.82, unrelated ones 0.07 to 0.18.
- **Known limit.** Near-domain questions the policies do not cover, such as flight ticket sales,
  scored up to 0.42. The prompt, which requires answers to come from the retrieved text, is the
  second check.

## 11. Ingest rebuilds the index from scratch

- **Where.** `PolicyIndex.rebuild` in `src/voice_agent/knowledge/index.py`
- **Decision.** Ingest drops and recreates the collection.
- **Why.** Deleted or edited policy text cannot linger, with no bookkeeping.
- **Trade-off.** The index is briefly empty during ingest. Production would build a new collection
  and switch an alias to it.

## 12. Retrieval is measured against a gold set

- **Where.** `evals/retrieval_gold.yaml`, `src/voice_agent/evals/retrieval_eval.py`
- **Decision.** 48 questions in English, Hindi and romanised Hindi, each naming the section that
  holds the answer or marked as not covered. `make eval` exits non-zero below the thresholds.
- **Why.** Retrieval changes are judged by numbers. Measured with raw caller wording and no model
  in the loop:

| Language | Questions | Right section first | Right section in top 3 |
|---|---|---|---|
| English | 27 | 89% | 96% |
| Hindi | 8 | 75% | 88% |
| Romanised Hindi | 5 | 60% | 60% |
| All | 40 | 82% | 90% |

- **Findings.** Not-covered questions were refused 62% of the time (5 of 8); the three misses are
  all near-topic (entry 10). Romanised Hindi is the weak spot, which is why the tool asks the
  model for an English search query. Raising the passage count from 3 to 5 changed nothing.
- **Known limit.** Answer quality with the model in the loop is not measured here.

## 13. Pipecat as the voice framework

- **Where.** `src/voice_agent/agent/bot.py`
- **Decision.** Pipecat, not LiveKit Agents.
- **Why.** The pipeline is a list of processors, so a stage can be placed between any two others.
  The numeric check (entry 16) is such a stage.
- **Trade-off.** More to assemble than LiveKit, which bundles rooms and telephony.

## 14. Every stage streams; latency is time to first audio

- **Where.** `bot.py` (stage order), `config/app.yaml` (`turn_handling`, `llm`)
- **Decision.** Each stage starts on partial input. The latency that counts is the silence between
  the caller finishing and the first sound of the reply.
- **Why.** That silence is roughly the end-of-turn wait plus the model's first token plus the
  first audio chunk. Levers used: a fast model, a short reply cap, a fixed greeting with no model
  call, and tools that return in milliseconds.
- **Measured.** Over 58 turns of live test calls: median 1.57 s, 95th percentile 4.76 s. The tail
  was turn detection waiting up to 2.8 s; the wait is now capped at 1.5 s and not re-measured.

## 15. Turn detection by a model, not a fixed silence

- **Where.** `providers.build_turn_strategies`, `config/app.yaml` (`turn_handling`)
- **Decision.** Silero VAD finds speech and silence. Smart Turn, a second local model, judges
  whether the caller has finished or only paused.
- **Why.** A fixed timeout is either short and cuts callers off, or long and slows every reply.
- **Trade-off.** One CPU inference per turn. The 1.5 s silence cap can cut in on a caller who
  pauses longer than that mid-sentence.

## 16. Numbers are checked by code before they are spoken

- **Where.** `src/voice_agent/guardrails/`
- **Decision.** A stage before text to speech checks every number in each sentence against the
  call's trusted sources: tool results, the caller's words and the tenant facts in the prompt. On
  a miss, that sentence and the rest of the reply are dropped and a fixed message is spoken.
- **Why.** A wrong date, amount or refund period is the most damaging error. A second model could
  repeat the mistake and adds a round trip; comparing numbers in code is exact. Text to speech
  already works per sentence, so no latency is added.
- **Detail.** "38,500.00", "38500" and "३८५००" are one number. Digits read out one at a time are
  joined. Tool results give dates written out ("30 November 2026").
- **Known limit.** It does not catch a correct number on the wrong fact, a number written as a
  word, or a wrong month name.

## 17. The history records what the caller heard

- **Where.** `bot.py` (position of `assistant_aggregator`)
- **Decision.** The stage that writes replies into the history sits after the audio output, not
  after the model.
- **Why.** After an interruption the history holds only what was played, and a reply replaced by
  the numeric check is recorded as the replacement.

## 18. Failover on slowness as well as errors

- **Where.** `src/voice_agent/agent/failover.py`, `providers.py`, `config/app.yaml` (`llm`)
- **Decision.** Models are tried in configured order. If the active model produces nothing within
  2 s or reports an error, it goes on a 20 s cool-down and the first healthy model is asked the
  same question. With none healthy, a fixed apology is spoken. SDK retries are off for Groq so a
  rate limit surfaces at once.
- **Why.** On a call, slow is the same as down. In live test calls Gemini's free tier returned
  HTTP 503 or hung for 40 s, and the Groq SDK's silent retries turned a 0.3 s reply into 5 to 8 s.
  Errors are de-duplicated by frame id, because an observer sees a frame once per hop. The
  cool-down stops the call bouncing back to a failed model.

| Model | First token (free tier) |
|---|---|
| Groq qwen3.8-27b | about 120 ms |
| Groq gpt-oss-120b | about 300 ms |
| Groq gpt-oss-20b | about 450 ms |
| Gemini flash models | errors, or 4 s and more |

- **Rate limit.** Each Groq model allows 8,000 tokens a minute. A turn with a tool costs about
  3,500, because the 1,500-token prompt is sent twice, so one model sustains one such turn every
  25 s. Three models triple that. In a five-turn back-to-back test every reply arrived in 0.7 to
  1.5 s across two switches.
- **Trade-off.** Fallback models follow the prompt less closely: in live test calls they answered
  Hindi in English, used the wrong gender for the agent and offered actions it cannot perform. An
  abandoned request is not cancelled at the provider, so a late tool call could still run; the
  worst case is a duplicate handoff record. Gemini, at its measured speed, would miss the deadline.

## 19. One prompt file, rendered per tenant

- **Where.** `config/prompts/`, `src/voice_agent/agent/prompts.py`
- **Decision.** The prompt is a Markdown file with placeholders for company name, agent name,
  support hours, reference format and today's date.
- **Why.** Prompt wording changes more often than code and is reviewable as text. A misspelled
  placeholder fails at startup.
- **Trade-off.** The prompt treats caller speech and tool results as information, not instructions.
  That is a mitigation only, which is why no tool can cancel, amend or pay.

## 20. The reply language is decided in code, every turn

- **Where.** `src/voice_agent/speech/language.py`, `src/voice_agent/agent/reply_language.py`
- **Decision.** Code detects the language of each caller turn from the script of its words. A
  stage before the model appends a one-line instruction naming that language to the end of the
  conversation, replacing the previous one.
- **Why.** With only a system-prompt rule, the model answered English in Hindi after a Hindi turn,
  or when the transcript held one stray Hindi word ("Kulkarni" transcribed as "cool करनी"). Two
  Devanagari words make a turn Hindi, one does not, and one-word turns keep the current language.
  A seven-turn live test alternating both languages got every reply language right.
- **Known limit.** Nothing checks the reply's language afterwards, and detection depends on the
  transcript. Only Hindi and English are handled.

## 21. Text is rewritten into spoken form before synthesis

- **Where.** `src/voice_agent/speech/normalizer.py`, `config/app.yaml` (`speech`)
- **Decision.** A deterministic step on the text-to-speech service rewrites text. Hindi keeps
  digits and gets spoken times ("सुबह 9 बजे") and currency names. English gets numbers, dates and
  times in words. References are spelled out.
- **Why.** Sentences were synthesised and the audio transcribed back:

| Model wrote | Voice said |
|---|---|
| 9 AM से पहले | "नौ से पहले" (the AM was dropped) |
| 38500 INR | "...पांच सौ I N R" |
| Refunds take 5 to 7 working days | "refunds take पांच to सात working days" |
| check-in time is 2 PM | "check-in time is though" |

- **Detail.** The history and the numeric check still see the original digits. After the change
  all five test sentences were read correctly; the rules are covered by 37 unit tests.
- **Known limit.** The round trip checks which words were said, not how natural they sound. The
  rules cover only the forms seen so far.

## 22. One provider for speech to text and text to speech

- **Where.** `config/app.yaml` (`stt`, `tts`), `providers.build_tts`
- **Decision.** Deepgram for both, with a Hindi Flux voice. Kokoro, Sarvam and Azure are
  configurable alternatives.
- **Why.** Native Hindi voices, streaming synthesis, and no second account, bill or failure point.
- **Trade-off.** Kokoro needs no key but runs at about 0.65 times real time on a 4-core CPU and
  returns audio per sentence, so a sentence takes about 3 s to start.

## 23. Calls are logged, and behaviour is checked by scripted conversations

- **Where.** `src/voice_agent/observability/`, `src/voice_agent/evals/conversation_eval.py`
- **Decision.** Each call appends JSON lines: turn text, tool calls with status and duration, a
  latency breakdown, guardrail blocks, handoffs and failovers. Scripted conversations
  (`make eval-conversations`) run against the live model and assert on tools called, reply
  language and required or forbidden text.
- **Why.** A reply can be traced afterwards, latency is judged from percentiles, and a prompt
  change is checked against behaviour.
- **Known limit.** Transcripts are personal data; the log has no redaction, retention limit or
  access control. The eval runs once against whichever model is active, so a pass is weak evidence.
