# Symbolic Recommendation Lab

Live recommendation prototype using MeTTa fpMiner and conditional mining for
behavioral-rule discovery, then PeTTaChainer for grounded point and pair proofs.
Python owns data loading, bounded workspace construction, orchestration,
metrics, and HTTP; it does not provide a fallback recommender.

## Active flow

1. Load MIND or a prepared dataset-agnostic causal replay.
2. Build pre-outcome candidate facts from article content and user history.
3. Mine supported target-aware structures in PeTTa from closed training cases.
4. Recount retained structures on the full training population and encode CTVs.
5. Ground candidate and candidate-pair facts in isolated PeTTaChainer channels.
6. Rank from proof-derived point evidence and a balanced pair tournament.
7. On feedback, update private user state, invalidate affected rankings, and
   rerank immediately. Mine accumulated complete cases asynchronously at the
   configured interval.

The current workspace includes bounded LLM content descriptors and frozen
text-vector observations. These create symbolic facts only; neither model
directly assigns recommendation scores.

For product use, candidate retrieval is a separate stage. A search, graph, or
embedding service should first select a bounded slate; `POST /api/rerank` then
orders that slate exclusively from PeTTaChainer proofs. The default contract
accepts at most 40 candidates, keeping the quadratic pairwise proof plan
bounded and preventing a corpus-sized request from entering the reasoner.

## Run

Requirements: Python 3.10 environment from `PeTTaChainer/.venv`, SWI-Prolog,
the compatible PeTTa runtime below, and any dataset files used by the run.

The Mindplex scoring integration primitives additionally require
`pip install -r recommendation/requirements-integration.txt`. The rule-source
hash implements `mindplex-rule-source-hash.v1`. Scoring receipts require shared
PostgreSQL; `ScoringReceipts.initialize()` creates the receipt table and
`run_isolated_scoring()` reserves an admitted operation, runs it in a disposable
process, validates its response and commits it before returning. The caller
must pass the remaining request deadline and use a serializable top-level scorer.
`delete_reader()` removes that reader's receipts, fences existing workers and
keeps a keyed tombstone to reject later retries. Every replica must use the same
secret deletion key (at least 32 random bytes); losing or rotating it without
migrating tombstones prevents the store from accepting requests. Tombstones are
still sensitive, require controlled access and do not remove data from backups.
The coordinated rule publication and scorer paths have an opt-in local
integration test; deployment remains.

The optional `python -m recommendation.cli.scoring_control` service exposes
authenticated rule-library reads and reader deletion, using
`SCORER_DATABASE_URL`, `SCORER_SERVICE_OWNER`, `SCORER_SERVICE_TOKEN` (at least
32 bytes), and a shared random 32-byte `SCORER_DELETION_KEY_HEX`. The v1 reader
erasure PUT/GET routes retain a permanent owner-scoped block and report purging
until all tracked workers have stopped. If a service crashes without
acknowledging worker cleanup, erasure remains purging for operator recovery;
it is not marked complete solely because a lease expired. All replicas must be
upgraded together before enabling erasure: older versions do not register
their live attempts. Run behind
TLS outside loopback. Its scoring POST implements the experimental
`grounded-balanced-rank.v2` policy and `mindplex-serializer.v1` for compatible
published artifacts. A service process admits one scoring operation at a time
and rejects additional work with HTTP 429. Prepare candidate source rows for
the backend from a compatible model without writing to either database:

```bash
python -m recommendation.cli.publish_rule_artifact --model model.json \
  --prepare --version 1 > candidate-rules.json
```

The local Mindplex integration now supports a safer reserved-ID publication
workflow. Stage the prepared facts with the admin-only backend
`POST /internal/symbolic-recommendation/rules/{version}/stage` route, then call
`POST /internal/symbolic-recommendation/rules/{version}/prepare` with the rule
count. Save the response `data` object as `reservation.json`: its `activeRows`
already contain the final IDs and normalized PostgreSQL REAL values. The old
active version remains visible during the build.

For a signed counted-mining bundle, prepare the scorer's build request:

```bash
python -m recommendation.cli.prepare_mindplex_build \
  --reservation reservation.json --bundle bundle.json \
  --publication-id build-1 > build-request.json
```

Submit the request to the scorer's rule-library-build job, using the publication
token and publication ID as the idempotency key. After it succeeds, compare the
ready artifact with the incumbent and have an admin review the evaluation.
The admin calls the backend's `POST .../rules/{version}/activate` with
`artifactId` and an `approval` object: first binding uses
`{"mode":"bootstrap","reason":"..."}`; subsequent changes use
`{"mode":"comparison","comparisonSha256":"sha256:...","incumbentArtifactId":"sha256-..."}`.
The comparison hash identifies the reviewed report; this is an admin attestation,
not a cryptographic proof that the report passed the review policy. The backend
uses `SYMBOLIC_SCORER_URL` and `SYMBOLIC_SCORER_API_KEY` to fetch the descriptor
directly from the scorer control service, verifies its source hash, and
atomically commits the exact reserved active rows, rule pointer, artifact
binding and approval. Stale preparations and competing activations fail closed.
`GET .../rules/active` returns the pointer and matching rows from one database
snapshot. Only a new version can replace a stale preparation.

The older standalone path publishes an artifact from already-active source rows:

```bash
python -m recommendation.cli.publish_rule_artifact --model model.json \
  --source-rows active-rules.json --version 1
```

The publisher uses `SCORER_DATABASE_URL` and `SCORER_SERVICE_OWNER`, verifies
the source rows and model with PeTTa, and prints the immutable descriptor.
That standalone publisher does not activate a library or bind it atomically in
Mindplex. It is retained for replay and must not be used as the coordinated
promotion path.
The legacy v1 scoring policy remains available for exact replay. The v2 policy
uses `history-by-recency.v1` timestamps and does not infer recent affinity from
legacy numeric-ID order or undated interactions.
Grounded proof helpers can
derive candidate topic/category/format, selected-view history affinity, and
pair comparisons with source fact IDs and original STVs. History affinity is
only asserted when every selected history post has one view and one topic fact;
missing or ambiguous history remains unknown. Point and pair proof roots can
share a single checked query and feed the champion's balanced-family tournament.
History metadata distinguishes the source count from the submitted selection;
partial history is accepted but cannot produce complete-history affinity.
The v2 scorer canonicalizes candidates and unordered fact inputs before inference.
The new point tie-break uses native proof STVs and is not yet benchmarked.
The policy rejects unsupported feature families and conjunctions whose
premises reuse history evidence. Reader summaries, skips and other actions are
accepted input facts but are not used by this policy. It is not the full MIND
champion and has not been validated for production or for Mindplex accuracy.
Pairwise proofs include rule and fact references, but do not yet expose
explicit compared-post and directional-margin records. Published artifacts require each
active source row to contain the exact full named MeTTa rule statement and a
matching truth value; backend compatibility must be confirmed before use.
Checked PeTTa queries disable beam pruning, report expansion and pending-agenda
counts, and fail closed when the search budget expires. The experimental
proof-node count is the number of native proof IDs allocated in the shared
query, including input leaves, inferred nodes and merged proofs. A native guard
stops allocation at the requested proof-node limit and retires the worker on
exhaustion. This is the proposed meaning of the API's `max_derivations`; the
definition still needs agreement with Mindplex. The
checked-query integration rejects untested PeTTaChainer source versions.

The first counted global-mining profile is available as a **local experiment**.
It validates the proposed frozen dataset and hash, represents each labelled
cell by one discovery witness, runs fpMiner in PeTTa at witness support one,
and recalibrates every returned rule against the exact labelled cell counts in
MeTTa. Unknown outcomes never enter the binary counts. The confidence constant
is 800, matching the existing point-calibration convention; it is not a claim
of empirically calibrated probabilities or independent readers.

```bash
python -m recommendation.cli.mine_counted --request counted-request.json \
  --template existing-serving-model.json --version 1 > mining-result.json
```

The result includes candidate rules, calibration parameters, lineage, and a
native-validated versioned runtime bundle. `runtime_bundle.model` can be saved
as `model.json` and handed to the existing source-row preparation and artifact
publisher above. Use a previously validated template whose scoring settings
are appropriate for the deployment. Compatible point rules based on long- or
recent-affinity are retained with their original CTV and template digest; the
content-only dataset cannot train or recalibrate them. Pair rules and rules
requiring unsupported features are not carried forward. Zero surviving mined
rules produce no bundle.

The Mindplex policy pair is `joint-opportunity-counts.v2` and
`complete-feed-session-opens.v1`. The `mindplex-counted-opportunities.v2`
wire cell includes both
`distinct_readers` (all observed readers) and `labelled_readers` (distinct
readers with an opened or certified not-opened outcome). Unknown outcomes are
excluded from binary calibration and cannot establish the labelled minimum.
In the legacy v1 schema, `distinct_readers` means labelled readers only.
Cross-language example fixtures are in `tests/fixtures/mining-counted-v2.json`
and `tests/fixtures/mining-result-v1.json`; the latter uses an example-only key.
The backend's frozen dataset is a separate camelCase representation; an adapter
must preserve its hash and map `labelledReaders` as well as its other fields.

The scorer control service can also run the provisional global-mining and
artifact-build endpoints. In addition to its scorer settings, configure:

- `SCORER_MINING_TEMPLATE`: path to a validated frozen serving-model JSON.
- `SCORER_PUBLISH_TOKEN`: separate bearer token of at least 32 bytes for mining
  and publication routes; it must differ from the scoring token.
- `SCORER_BUNDLE_SIGNING_KEY_HEX`: shared secret of at least 32 random bytes,
  hex encoded, identical and stable across replicas and restarts.
- `SCORER_JOB_ADDRESS_SPACE_MB`: per-process virtual address-space cap, 512 to
  16384 MiB, default 4096. Children inherit the cap; it is not a combined RSS
  limit for the whole process tree. Use a container/cgroup limit as well.

The service accepts `POST/GET/DELETE /v1/recommendation/mining-jobs` and
`POST/GET /v1/recommendation/rule-library-builds` (GET and DELETE use the ID
as the last path component). Requests are frozen and fingerprinted in shared
PostgreSQL, with a fixed database-clock deadline and owner-scoped identity.
There is one admitted worker per job kind across replicas. A worker waits for
its process group to be registered before native work begins, then executes in
that disposable group; cancellation fences completion immediately and
returns success only after cleanup. If cleanup is not yet confirmed, DELETE
returns 503 and the caller can retry. A failed or abandoned worker remains
quarantined if its process-group termination cannot be confirmed; an operator
must investigate it before capacity can be released. Queued jobs can be picked
up after a service restart. On Linux, a recorded expired worker can be retired
automatically only when its process group is confirmed absent in the same boot
and PID namespace. Other abandoned attempts remain quarantined; a lease expiry
alone never permits a replacement worker.

The `recommendation-counted-bundle.v1` HTTP bundle carries `model_json` as a
string to preserve the scorer model's numeric representation. The service signs
it with HMAC-SHA256 and requires a valid signature and matching dataset/run
lineage on build. Decode `model_json` to obtain the provisional version-1 model, then use the
source-row preparation command above. The backend assigns the final version
and fact IDs, marks the intended rows active, and hydrates the STVs through
PostgreSQL REAL before hashing them. In this initial profile each binding's
`candidate_id` and `rule_id` are the same compiled rule ID. Source rows must
have matching one-to-one bindings. Artifact insertion and successful build
receipt commit together after a live-lease check. Reusing an owner/version for
different package content fails. The HMAC key must be retained for as long as a
bundle may be rebuilt; key rotation and artifact cleanup are not automated.

The mining result includes `retained_rule_rows` for history rules carried from
the template. The backend must stage and bind these rows alongside the chosen
new rules. A build that omits a carried history rule is rejected instead of
silently publishing a content-only model. These inherited rules retain their
original evidence; evaluate them on Mindplex data before activation.

Source certification and distinct-reader counts remain caller attestations.
An aggregate container memory limit, capacity testing at the full proposed
input ceilings and Mindplex's historical-snapshot adapter remain integration work. Agree the
provisional profile, signed bundle schema and calibration policy with the
backend before enabling the service.

To compare two prepared artifacts without changing the active version:

```bash
python -m recommendation.cli.evaluate_challenger \
  --manifest heldout-slates.json --scorer-url http://127.0.0.1:7072 \
  --incumbent sha256-... --challenger sha256-... \
  --promotion-policy review-policy.json
```

`SCORER_SERVICE_TOKEN` authenticates these calls. The `mindplex-heldout-slates.v1`
manifest contains an evaluation ID, training freeze and evaluation-window times,
a 24-hour settled-outcome cutoff, a versioned outcome policy, an explicit
`negative_labels_certified: true` attestation, and `slates`. Each
slate records an impression ID, observation and snapshot-recording times, the
complete pre-exposure scoring request, a `rule_hydration` object containing the
actual pinned rule-read metadata for each artifact, and an `outcomes` map from
every candidate ID to `opened`, `not_opened`, or `unknown`. The comparison submits identical
facts and candidates to both artifacts and reports macro impression AUC, proof
coverage, labelled counts and exclusions. AUC compares the returned scores and
counts ties as half; these scores are not asserted to be probabilities. It makes
no promotion decision. The optional review policy is a JSON object with
`schema_version: "mindplex-promotion-policy.v1"`, integer `minimum_impressions`,
`minimum_readers` (at least 2), and `bootstrap_samples` (100–10000), plus
`minimum_coverage` and `minimum_auc_delta` between 0 and 1. The check reports
whether both artifacts meet the coverage requirement and the paired 95% lower
bootstrap percentile of the macro AUC difference exceeds the specified delta.
Bootstrap sampling is clustered by reader and uses a deterministic seed from
the manifest. Set and record the policy before examining evaluation results;
the code cannot establish when it was chosen. This check is for review only,
not activation or proof of future performance. Chronology and outcome certification are caller attestations; hashes cannot
prove that a snapshot actually existed before its impression.

Artifacts hash their source rows including IDs, so the coordinated workflow
reserves final IDs before building rather than binding shadow-row IDs. The
current Mindplex backend has its own shadow-scoring client: it sends requests
directly to `/v1/recommendation/score-slates` and checks the pinned rule hash.
Its scheduler can resolve the active artifact with
`SYMBOLIC_SHADOW_ARTIFACT_ID=active` on the accompanying backend review branch.

The separate `/v1/batch` bridge supports an earlier backend adapter with
`/internal/symbolic-recommendation/input`; the current backend branch does not
provide that endpoint. Do not point this bridge at the current branch without
implementing and verifying that hydration contract.

To run the receipt integration tests, set `RECOMMENDATION_RECEIPT_TEST_DSN` to
an isolated PostgreSQL test database; the tests create and remove a separate
schema. Never point them at a production database.

From the workspace containing `recommendation/`, `PeTTa/`, and
`PeTTaChainer/`:

Prepare a separate runtime copy once. The script checks the installed
translator fingerprint and refuses unknown versions rather than patching them
silently. It does not modify the PeTTa or PeTTaChainer installation.

```bash
PeTTaChainer/.venv/bin/python recommendation/cli/prepare_petta_runtime.py \
  PeTTaChainer/.venv/lib/python3.10/site-packages/petta/_runtime \
  recommendation/runtime/petta
export PETTA_PATH="$PWD/recommendation/runtime/petta"
export PYTHONPATH=PeTTaChainer
```

Use the installed `petta` package with `PETTA_PATH`: the separate
`PeTTa/python` checkout may not have the translator required by PeTTaChainer.

Fast deterministic demo:

```bash
PeTTaChainer/.venv/bin/python -m recommendation --fixture
```

Current prepared MIND workspace:

```bash
PeTTaChainer/.venv/bin/python -m recommendation \
  --replay-data recommendation/dataset/llm-workspace-canonical-v3.json.gz
```

Raw MIND-small replay:

```bash
PeTTaChainer/.venv/bin/python -m recommendation \
  --mind recommendation/dataset/MIND_small_x1.zip \
  --training-behaviors recommendation/dataset/MINDsmall_train.zip \
  --text-embeddings recommendation/dataset/MIND_small_x1.text-embeddings.npz \
  --max-train-cases 20000 --max-eval-impressions 500 --seed 7
```

The optional official training behavior source restores timestamps for the
RecZoo projection and enables chronological six-hour evidence. Without it,
RecZoo uses its source order and backs the recent signal off to global counts.
For repeated-user evaluation, add `--evaluation-behaviors` and
`--max-eval-users`; omit `--max-eval-impressions` so complete user sequences
are retained.

EB-NeRD transfer replay:

```bash
PeTTaChainer/.venv/bin/python -m recommendation.adapters.ebnerd \
  --root recommendation/dataset/ebnerd_small \
  --output recommendation/dataset/ebnerd-small-symbolic.json.gz \
  --max-train-cases 20000 --max-eval-impressions 2000 --seed 7
```

Open <http://127.0.0.1:7070>. Browser supplies infinite proof-ranked feed,
click/skip feedback, state inspection, mining controls, and replay benchmark.

## Isolated scorer startup

Mine and compile one immutable model artifact outside the request path:

```bash
PeTTaChainer/.venv/bin/python -m recommendation \
  --replay-data recommendation/dataset/llm-workspace-canonical-v3.json.gz \
  --config-file selected-model.json \
  --export-serving-model symbolic-serving-model.json \
  --export-only
```

Start the production gateway with two isolated scorers. Only port 7070 is
public; scorer ports bind to loopback:

```bash
PeTTaChainer/.venv/bin/python -m recommendation \
  --replay-data recommendation/dataset/llm-workspace-canonical-v3.json.gz \
  --serving-model symbolic-serving-model.json \
  --host 0.0.0.0 --port 7070 \
  --workers 2 --worker-start-port 7171
```

The gateway uses deterministic user/session affinity, bounded request admission,
body and upstream limits, readiness checks, and automatic scorer replacement.
After a scorer restart, its old browser sessions automatically receive a new
proof-ranked stream with `reset=true`. Serving workers are immutable: mining,
configuration, dataset replacement, tuning, and training-confirmation routes
are rejected. Publish a new digest-validated frozen model through the offline
control plane instead.

Example external-retrieval handoff:

```bash
curl -sS http://127.0.0.1:7070/api/rerank \
  -H 'Content-Type: application/json' \
  -d '{"user":"u1","candidates":["n1","n2","n3"],"limit":3}'
```

Candidate IDs must already exist in the loaded frozen corpus. Optional
`contexts` are keyed by candidate ID. Duplicate IDs, unknown context keys,
oversized slates, and requests exceeding the pair-comparison budget are
rejected before proof materialization.

For bounded in-process multi-user jobs, `app.batch_scoring.score_batch` returns
one complete slate and its model version per `ScoringJob`. It is not a
distributed job queue or a Mindplex database adapter. The offline case contract
in `core.training_cases` and `core.miner_cases` retains pre-display context
and excludes unknown outcomes before constructing miner events.

`/health/live` reports process liveness. `/health/ready` succeeds only when all
scorers have loaded and prewarmed every point and pair proof channel.
`/api/state` verifies model/config/dataset agreement across the pool and returns
aggregate counters. Put TLS, authentication, rate limiting, and durable event
storage in the platform ingress/data plane; the bundled gateway intentionally
owns only local inference orchestration.

On the current 20k-event MIND workspace, the optimized frozen scorer produced
a fresh 40-candidate, 780-comparison page in `205.3ms` median across 12 users
(`159.6–295.5ms`). Its next queued infinite-scroll page took `6.1ms`.
Incremental proof-backed skip feedback reranked 39 remaining candidates in
`133.3ms`, recomputing only affected point cases while replaying the existing
pair proofs. These are single-machine engineering measurements, not capacity
percentiles.

## Current measured result

Retained MIND-small development replay used 19,996 training exposures and 500
complete validation impressions containing 18,139 candidates:

- served AUC: `0.6890846301`
- proof-derived AUC: `0.6890548267`
- served-AUC impression-bootstrap 95% interval: `[0.6659, 0.7148]`
- pointwise symbolic AUC: `0.6129`
- pair-pipeline delta over pointwise: `+0.0762`, 95% interval
  `[0.0541, 0.0990]`
- MRR: `0.3416`
- nDCG@5: `0.3799`
- nDCG@10: `0.4387`
- proof coverage: `100%`

On the separate EB-NeRD-small transfer replay, the unchanged champion produced
proof AUC `0.5681`. Adding one mined causal-momentum predicate—six-hour article
CTR shrunk toward its causal long-term rate—produced proof AUC `0.6104`. The
paired delta was `+0.04233`; its impression-bootstrap 95% interval was
`[+0.03668, +0.04824]` and its user-cluster interval was
`[+0.03671, +0.04779]`. The MeTTa miner retained the momentum relation from
19,999 training exposures and PeTTaChainer applied its proof alongside the
seven unchanged champion pair rules over 2,000 impressions and 24,268
candidates. This is transfer development evidence, not a hidden-test or online
causal result.

On the timestamp-free MIND RecZoo projection, the same profile backs off to the
causal full-stream Beta(1,9) article posterior. A matched 500-impression replay
improved proof AUC from `0.6854` to `0.6919` and served AUC from `0.6854` to
`0.6921`. The proof-AUC delta was `+0.00653`, with paired impression 95%
interval `[-0.00481, +0.01828]`; it is therefore a promising but inconclusive
challenger on MIND and is not the default profile.

The MIND number is development evidence on logged slates, not hidden-test,
online-causal, transfer, or SOTA evidence. Exact direct reconstruction matched
every PeTTaChainer slate order and score signature, establishing faithful
execution of implemented proof semantics.

The latest bounded production-pool probe measured 75 uncached fresh-user
first-page requests across two isolated scorers. At concurrency 1/2/4/8, p50
latency was `220 / 216 / 337 / 671 ms`; p95 was
`345 / 425 / 736 / 1,288 ms`. Peak throughput was `6.09 requests/s`, with zero
failures. Against the preceding retained probe, p50 improved by `36% / 51% /
40% / 29%` and peak throughput improved by `50%`. The earlier full process-tree
run measured `3.00 GiB` peak RSS, `136%` mean CPU, and `373%` peak CPU. Worker
termination, automatic restart, readiness recovery, and browser-session reset
remain covered by the gateway tests.

Machine-readable evidence is retained in `results/benchmark-summary.json`.
The summary records SHA-256 identities for the full local artifacts, which stay
outside Git because they contain tens of thousands of per-case observations.

## Source layout

```text
adapters/       dataset adapters and causal replay construction
app/            server, live state, ranking, and orchestration
cli/            data extraction and runtime probes
core/           symbolic encodings, interests, and CTV estimation
evaluation/     replay comparison, parity, and promotion gates
features/       content, semantic, recency, and relational observations
integrations/   PeTTaChainer, NL2PLN, and LLM boundaries
miner/          executable MeTTa fpMiner programs
mining/         incremental and target-aware mining workspaces
pipelines/      reproducible dataset projections
tests/          unit, integration, and browser contracts
web/            browser client
```

`python -m recommendation` is the only supported server entry point.

## Tests

```bash
# Fast deterministic contracts
PeTTaChainer/.venv/bin/python -m pytest recommendation/tests/unit -q

# Real component boundaries
PeTTaChainer/.venv/bin/python -m pytest recommendation/tests/integration -q

# Requires Firefox, geckodriver, and working reasoner runtime
PeTTaChainer/.venv/bin/python -m pytest recommendation/tests/browser -q
```

Tests remain separated by behavior. Generated caches and duplicate historical
experiment fixtures are not retained.
