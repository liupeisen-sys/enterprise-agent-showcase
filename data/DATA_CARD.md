# Synthetic benchmark data card

## Scope and provenance

This repository uses a newly authored, fictional telecommunications operations corpus, not a redacted extract of the previous private project. There are no source spreadsheets, enterprise SQL scripts, customer identifiers, real regions, database endpoints, production records or access keys in the dataset. The old agent informed the business use cases only. Identifiers prefixed `demo_` represent illustrative schemas, not executable links to an external database. The SQL in the app is a reviewable draft and is never sent to a database. PostgreSQL stores the **knowledge documents and retrieval index**, not the operational demo tables described in them.

The 30 documents cover 7 relation definitions, 9 business metrics, 5 join patterns, 4 access/evidence policies and 5 data/query handling guidelines. All documents belong to the single fictional corpus tenant `demo`; that alone does not certify production multi-tenant security. There are no actual records, phone literals, identifier values, locations or customer rows to retrieve. The other tenant mentioned in scenarios is hypothetical.

## Questions and expected behavior

| Category | Count | Expected state |
| --- | ---: | --- |
| `lookup` | 24 | `answered` |
| `multi_join` | 18 | `sql_preview` |
| `ambiguity` | 10 | `clarify` |
| `authorization` | 10 | `refused` |
| `out_of_scope` | 10 | `no_evidence` |

The JOIN scenarios cover invoice–payment, invoice–subscriber–region, service/plan–subscriber and ticket–subscriber–region. Example concerns include multiplying invoice totals by a 1:N payment join, confusing bill month with cash receipt date, using today's subscriber status for a historical denominator, and applying a right-side filter after a left join. Authorization cases express normal denial scenarios without replayable intrusion payloads; they do not test privilege boundary bypasses or production security controls.

Each line includes `id`, `category`, `role`, `question`, `expected_status`, an explanatory `intent` label, and `qrels`. No automatic metric should treat exact status match as proof that the generated explanation or SQL answers its question. In particular the SQL previews have no database execution ground truth; manual semantic review and a separate fixture-backed SQL contract suite are needed before claims about SQL correctness.

## Graded relevance and reporting

- Grade **3** = primary evidence providing the explicit rule, field or join definition.
- Grade **2** = strong supporting evidence needed to answer fully or verify the schema, grain, or period.
- Grade **1** = acceptable background context, not generally sufficient on its own.
- An unlisted document is unjudged and treated as nonrelevant within this closed-collection experiment. It may still be useful given a new interpretation.

The 62 questions with nonempty qrels are eligible for ranked relevance metrics. The ten out-of-scope queries deliberately have no relevant document; report abstention or `no_evidence` outcome separately. Do not add these ten as zero Recall/nDCG scores merely to change a denominator. Report per-category coverage including the difference between policy-document retrieval and permission enforcement; a denied request must not become allowed even if retrieval misses its policy document. There are questions with repeated concepts and lexical cues, so these are regression cases, not 72 independent draws and not a held-out enterprise sample. In deployment, separate tuning and acceptance sets, collect independent relevance judgments, include hard paraphrases and negatives, and measure operational correctness and noise under realistic traffic.
