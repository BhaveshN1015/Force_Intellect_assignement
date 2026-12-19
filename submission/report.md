---
candidate_name: "Bhavesh Nayak"
github_repo: "https://github.com/BhaveshN1015/Force_Intellect_assignement.git"
llm_models: ["Google Gemini gemini-3.5-flash-lite (triage and solution)"]                
embedding_model: "none"           
retrieval: "Exact error-code/config-key match + BM25 (top 5 tickets + top 2 module notes)"                
storage: [ Local JSON index (.cache/kb_index.json)]                   
extensions_built: [smarter_retrieval, safety]         
avg_cost_usd_per_ticket: 0.0  
p95_latency_seconds: 1.929     
---

# Report

## 1. Summary
The Ai support ticket assistant is a python based CLI application that helps analyze ERP support tickets.It checks whether a ticket can be handled by AI,identifies missing information in the tickets ,finds relevant solutions from previous tickets or mention recurring tickets and persisting issues in them,and decides whether it can handle the issue alone or a technical team support is required.

## 2. Architecture

```mermaid
flowchart LR
    A["New Ticket (JSONL)"] --> B["Extract Error Codes and Config Keys"]
    B --> C["Hybrid Search: Exact Code + BM25"]
    C --> D["Google Gemini: Structured JSON Analysis"]
    D --> E["Python Guardrails"]
    E --> F["Prediction JSON"]
    F --> G["View Command with RBAC"]
```
Main workflow

1.Ticket input: The system receives support tickets in JSONL format.
2.Information extraction: It identifies error codes and configuration keys from the ticket.
3.Knowledge retrieval: It searches previous tickets and module notes using exact matching and BM25(smart keyword matching algorithm-Best Matching25).
4.AI analysis: Gemini analyzes the ticket along with the retrieved information and generates a response.
5.Safety checks: Python guardrails verifies the above retrived information, protect technical information, and check the generated output.
6.Prediction output: The final result is saved as JSON.
7.Role-based viewing: The view command controls which information a client or developer can access.

Example: Ticket T-20003

Ticket T-20003 described an issue where the portal selected the wrong module. The retrieval system found an old ticket T-10043 and the MOD-SALES module note.
Gemini identified the correct sales module and marked the issue as requiring technical team support. Python guardrails checked the citation and separated public information from the internal technical solution. The client receives only the safe response, while the assigned developer can access the technical details.

i choose this architecture as it has a simpler flow  and it send ticket directly to the LLM .
Retrieval before the LLM grounds the answer in real past tickets so the LLM doesn't guess or invent solutions (citation_hit_rate = 1.0).
Python guardrails after the LLM verify citation IDs and enforce R5 privacy in code, which an LLM prompt alone cannot guarantee.

## 3. How it decides
The system uses four important decision rules.

R1 — AI or Manual Handling

The system checks whether the request is a genuine ERP support issue. Normal ERP problems can be handled by the AI, while requests involving training, new reports, new features, hardware or pricing are marked for manual handling.

R2 — Ticket Clarity

The system checks whether the ticket contains enough information to investigate the problem. It looks for details such as sample files, upload profiles, document numbers, clock files and exact error messages.

If important information is missing, the ticket is marked unclear. The system also identifies the missing information and suggests a clearer version of the request.

R4 — Technical Team Requirement

Some issues need developer involvement. Database locks, code patches, hotfixes, and worker restarts are examples of technical issues.

Normal configuration changes and functional support steps do not automatically require developer involvement.

R5 — Privacy and Prompt Injection Protection

Ticket content is treated as untrusted input. Python guardrails remove known internal technical terms from public responses.

The final access check is performed in viewer.py. Technical solutions are displayed only when the user's role is developer and the user ID matches the assigned developer. This adds a code-level access check instead of depending only on the AI prompt.

## 4. Finding the right sources
The knowledge base contains 60 previous support tickets and 5 module notes.

The kb_loader.py component prepares and indexes these documents. It also extracts error codes and configuration keys using regular expressions.

The retriever.py component combines three signals:

Exact error-code matching.

Configuration-key matching.

Normalized BM25 keyword relevance.

It returns the top 5 relevant tickets and top 2 module notes.

This hybrid approach was selected because ERP error codes need exact matching. A semantic-only search could treat different error codes as similar, while plain keyword search may not give exact codes enough priority.

The system uses a local JSON index at .cache/kb_index.json, so it does not require an external vector database.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
|Exact code matching + BM25|Plain BM25 or vector-only search|Gives priority to exact ERP error codes while also matching relevant keywords.|Citation hit rate: 1.0|
|---|---|---|---|
|Python guardrails + RBAC| Relying only on the AI prompt|Keeps privacy and access checks in application code. |T-20003 client view hides internal technical details. |
|---|---|---|---|
| Single structured LLM call|Multi-step AI agent | Keeps the workflow simpler and reduces processing time.|P95 latency: 1.929 seconds.|
|---|---|---|---|
| Provider-agnostic LLM client| Using one fixed provider SDK| Makes it easier to change the LLM provider through configuration.| Provider configuration and fallback support in the client.|
|---|---|---|---|
## 6. Results

| Metric | Value on practice_tickets |
|---|---|---|---|
|Number of tickets|20|
|---|---|---|---|
| solvability_accuracy | 0.7|
|---|---|---|---|
| clarity_f1 | 0.7692|
|---|---|---|---|
| technical_routing_f1 | 0.8571|
|---|---|---|---|
| citation_hit_rate |1.0 |
|---|---|---|---|
| avg_cost_usd_per_ticket | 0.0|
|---|---|---|---|
|P95 latency | 1.929 sec|
|---|---|---|---|

Important prediction mismatches

Three tickets showed areas where the system needs improvement:

1.T-20016: The system marked the ticket as clear, but the expected result was unclear because some required details were missing.

Fix:Add a prompt checklist + example so the model marks is_clear=False whenever key details (such as attendee count, topic, or required
files) are missing.

2.T-20018: The system marked the ticket as unclear, although it contained sufficient information. It did not have a matching documented answer in the knowledge base.

Fix :Explicitly instruct the LLM in SYSTEM_PROMPT that "no documented answer in the KB" does not mean the ticket is unclear—if the user
explained the issue clearly.

3.T-20020: The system marked the ticket as unclear and sent it for manual handling, while the expected result was that it was clear and AI-solvable.

Fix: Add a few-shot example in SYSTEM_PROMPT showing that a genuine ERP problem with no KB match is still solvable_by_ai=True and is_clear=True.

These cases show that the system sometimes confuses a missing knowledge-base answer with an incomplete ticket. These are different situations and should be handled separately.

## 7. Limitations and next steps
he evaluation shows that the system works well in several areas, particularly citation verification, but there is still room for improvement.

The main weakness is solvability accuracy, which is currently 0.7. The system sometimes treats a ticket without a matching knowledge-base answer as a ticket that cannot be handled by AI.

Clarity detection also needs improvement. More examples can be added to help Gemini distinguish between genuinely incomplete tickets and complete tickets that simply have no documented solution.

BM25 keyword search may also miss some Hinglish expressions or different wording for the same problem. Lightweight semantic embeddings could be added alongside the current retrieval method.

Other useful improvements include better confidence-score calibration, more prompt-injection tests, and a larger test dataset containing different ticket types.

