# AfyaPlus Insurance Verification and Clinical Routing Agent

A RAG-powered agent for clinic staff. It answers insurance and routing questions from a local knowledge manual with citations, does the arithmetic with typed tools, and keeps phone numbers and emails away from the model.

Built for the Moringa Applied AI Engineering (Cohort 2) Week 2 Capstone. The knowledge manual is synthetic and must not be used for real patients.

## The Problem

| Failure | What it looked like | How this fixes it |
| --- | --- | --- |
| Invented policy details | The model guessed co-pays and rules | Answers must cite the manual, and unsupported figures are refused |
| Unreliable arithmetic | The model did sums in its head | Typed tools with input checks |
| Personal data sent to a provider | Phone numbers and emails in prompts | Masked first, restored at the end |

## How It Works

```
User message
   |
   v
1. Privacy mask        phone -> [PHONE_1], email -> [EMAIL_1]   (mapping stays in memory)
   |
   v
2. Emergency check     red-flag phrase? -> fixed escalation reply, no model call
   |
   v
3. Agent (LangChain)   search_manual ----> LlamaIndex vector index over knowledge_manual/
   |                   calculate_dose_volume, calculate_bmi, calculate_copay
   v
4. Source check        citations and manual figures must appear in retrieved passages
   |
   v
5. De-mask             originals restored for the person at the desk
```

## Orchestration Design Choices

| Choice | Reason |
| --- | --- |
| LlamaIndex for ingestion and retrieval, LangChain for the agent | Each does what it is strongest at. A small `BaseRetriever` subclass joins them and is exposed with `create_retriever_tool`. |
| Chunk on Markdown headings | One chunk is one complete guideline, so a rule is never cut in half by a token window. |
| `text-embedding-3-small`, index persisted to `storage/` | Embeds once. A hash of the manual and model name triggers a rebuild when either changes. |
| Similarity cutoff 0.25, top 3 | In spot checks, unrelated questions scored below 0.15 and related ones above 0.30. Below the cutoff the tool returns `NO_CONTEXT`. |
| Four tools only | One for knowledge, three for arithmetic, each with type hints, a docstring and input validation. |
| Emergency route in plain code | Escalation must not depend on a model, a network or a budget. |
| Memory of the last 5 turns, including retrieved passages | Follow-up questions reuse the manual text instead of the model's memory. |

## Token & Cost Management

- `openai/gpt-4o-mini` through OpenRouter, temperature 0, `max_tokens=500`.
- History is cut at whole turns, so a tool call is never separated from its result.
- At most 3 passages per search, 6 agent steps, 30 second timeout and 1 retry per call.

## Compliance Guardrails (Kenya Data Protection Act, 2019)

The [Act](https://new.kenyalaw.org/akn/ke/act/2019/24) sets out data protection principles (s.25), protection by design and by default (s.41), rules for health data (ss.44 to 46) and conditions for transfers outside Kenya (ss.48 and 49). This prototype addresses parts of them; it is not a compliance certification.

- **Masking by design:** Kenyan mobile, landline and toll-free formats (`07..`, `01..`, `020..`, `041..`, `0800..`, `+254`, `254`, `00254` or no prefix, with spaces, dashes, dots, slashes or brackets) and emails are replaced before the model, the embedding call or memory see them.
- **Local mapping:** tokens map to originals only in process memory, one vault per session.
- **No content logging:** verbose agent output is off and errors log the exception type only.
- **Provider restriction:** chat requests ask OpenRouter for providers that do not collect data.
- **Fail closed:** an error, an unknown citation or a figure not found in the manual returns a "refer to a human" reply.

## Setup

Requires Python 3.12 or newer and an OpenRouter key.

```bash
cp .env.example .env          # add OPENROUTER_API_KEY
uv sync                       # or: pip install -r requirements.txt pytest
```

## Usage

```bash
uv run python app.py          # interactive chat
uv run python app.py --show-masked "I'm on the Gold plan, call 0712 345 678. What is my co-pay?"
uv run pytest test.py         # offline tests, no API calls
uv run python test.py         # live multi-turn demo
```

## Repository Structure

```
app.py               agent: masking, retrieval, tools, memory, checks
test.py              offline tests and the live demo
knowledge_manual/    guideline files (add .md files to extend)
docs/                saved test and demo output
.env.example         configuration template
pyproject.toml, uv.lock, requirements.txt
```

## Sample Outputs

Full output is in [docs/demo_run.txt](docs/demo_run.txt) and [docs/test_run.txt](docs/test_run.txt).

```
User:           I'm on the Silver plan. My number is 0712 345 678 and my email is wanjiku@example.co.ke. What is my outpatient co-pay?
Model received: I'm on the Silver plan. My number is [PHONE_1] and my email is [EMAIL_1]. What is my outpatient co-pay?
Tools used:     search_manual
AfyaPlus:       Your outpatient co-pay on the Silver plan is 20 percent.
                [source: insurance_verification.md > Plan tiers and co-payments]
```

## Known Limitations & Risks

- Names, ID numbers, member numbers and health details are **not** masked, and they do leave Kenya to reach the model. Real use needs a lawful basis, a data protection impact assessment and a transfer review.
- The provider restriction is set on chat requests, not on embedding requests.
- The source check verifies citations and tool figures, not every sentence of the answer.
- The emergency list is short (English and a little Swahili) and can also trigger on policy questions about those symptoms.

## Next Steps

1. Mask names and member numbers.
2. Have clinic staff check the manual and the emergency phrases.
3. Settle the legal basis for sending health details abroad.

