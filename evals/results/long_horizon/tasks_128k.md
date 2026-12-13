# 单次输入达到 128K 的 DeepSWE 1.1 任务

**113 条轨迹中有 97 条达到 128K，其中 89 条在之后的轮次仍有成功写入。** 这 89 条里，43 条原始评分为 1，44 条评分为 0 且正常结束，2 条异常结束。其余 8 条达到 128K 后没有记录到成功的 `edit` 或 `write`。

[完整 CSV](tasks_128k.csv) · [原始 113 条轨迹的峰值与版本](screen.json) · [272K 回放报告](SUMMARY.md)

## 筛选方法

- 使用本地 `qwen3.8-27b-pi-xhigh` 运行记录。按项目的 128K 配置，单次请求输入 `input + cacheRead + cacheWrite ≥ 131,072` 即入选。输出 token 不计入输入。
- 首达轮从 1 开始，按模型回复计数。剩余轮数和后续写入都从首达轮的下一轮算起。写入只统计 `is_error=false` 的 `edit` 和 `write`，不推断其他工具的文件操作。
- 评分取自原始 `run.json` 的 `reward`。各组按后续写入次数降序排列。CSV 另列总轮数、达到 128K 的请求数及首达后 16 轮内的成功写入次数。
- 本次只筛选外部轨迹。Stratum 自主运行这些任务时，输入峰值、压缩时机和测试结果仍需实测。

若沿用已有回放的 16 轮观察期，第一组中有 **39 条**在首达后至少还剩 16 轮，且接下来 16 轮内出现过成功写入。可在 CSV 中筛选 `status=completed`、`reward=1`、`remaining_turns>=16` 和 `writes_next_16_turns>0`。

## 正常结束且后续有写入，原始评分为 1（43 条）

| 任务 | 输入峰值 | 首达轮 | 剩余轮数 | 后续写入 | 评分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `datacurve/dynamodb-toolbox-lazy-recursive-schemas` | 257,963 | 71 | 284 | 111 | 1 |
| `datacurve/dynamodb-toolbox-conditional-attribute-requirements` | 258,245 | 110 | 166 | 76 | 1 |
| `datacurve/arktype-json-schema-refs-dependencies` | 258,122 | 112 | 329 | 55 | 1 |
| `datacurve/valibot-recursive-schema-composition` | 258,543 | 32 | 141 | 44 | 1 |
| `datacurve/python-statemachine-state-data-scoping` | 220,993 | 44 | 167 | 44 | 1 |
| `datacurve/go-git-worktree-merge-conflicts` | 258,108 | 60 | 219 | 42 | 1 |
| `datacurve/pwntools-tube-multiplexing` | 256,217 | 51 | 178 | 41 | 1 |
| `datacurve/oxvg-structural-selector-preservation` | 257,954 | 58 | 260 | 37 | 1 |
| `datacurve/narwhals-rolling-window-suite` | 257,754 | 149 | 188 | 37 | 1 |
| `datacurve/tengo-destructuring-bindings` | 253,936 | 80 | 160 | 36 | 1 |
| `datacurve/goreleaser-retry-publish-auditing` | 195,032 | 114 | 108 | 24 | 1 |
| `datacurve/tomlkit-toml-table-converters` | 217,409 | 48 | 68 | 23 | 1 |
| `datacurve/pebble-durability-wait-apis` | 239,570 | 67 | 147 | 19 | 1 |
| `datacurve/happy-dom-abort-pending-body-reads` | 204,258 | 99 | 81 | 17 | 1 |
| `datacurve/bandit-interprocedural-taint-checks` | 195,915 | 57 | 68 | 17 | 1 |
| `datacurve/opa-template-string-reconstruction` | 221,399 | 163 | 164 | 16 | 1 |
| `datacurve/tengo-callable-instance-isolation` | 213,104 | 56 | 70 | 16 | 1 |
| `datacurve/query-persist-restored-query-state` | 217,344 | 92 | 99 | 15 | 1 |
| `datacurve/cliffy-config-file-parsing` | 185,462 | 105 | 87 | 15 | 1 |
| `datacurve/sqlite-utils-safe-import-checkpoints` | 255,211 | 82 | 168 | 13 | 1 |
| `datacurve/meriyah-explicit-resource-declarations` | 214,791 | 60 | 65 | 13 | 1 |
| `datacurve/anko-default-function-arguments` | 229,159 | 46 | 78 | 12 | 1 |
| `datacurve/drizzle-orm-window-function-builders` | 179,838 | 122 | 58 | 12 | 1 |
| `datacurve/go-genai-streamed-function-args` | 187,509 | 80 | 59 | 11 | 1 |
| `datacurve/adaptix-name-mapping-aliases` | 173,244 | 103 | 53 | 11 | 1 |
| `datacurve/actionlint-action-pinning-lint` | 167,735 | 68 | 44 | 11 | 1 |
| `datacurve/httpx-deterministic-cookie-store` | 159,782 | 74 | 33 | 11 | 1 |
| `datacurve/kombu-virtual-queue-dead-lettering` | 191,233 | 73 | 37 | 10 | 1 |
| `datacurve/fd-deterministic-multi-key-sorting` | 200,105 | 57 | 45 | 8 | 1 |
| `datacurve/numba-stencil-boundary-modes` | 181,308 | 73 | 59 | 8 | 1 |
| `datacurve/ytt-jsonpath-query-api` | 173,883 | 81 | 47 | 8 | 1 |
| `datacurve/arcane-drift-detection-baselines` | 166,516 | 78 | 51 | 8 | 1 |
| `datacurve/skrub-duration-encoding` | 161,863 | 84 | 47 | 8 | 1 |
| `datacurve/mobly-grouped-test-barriers` | 160,422 | 60 | 32 | 8 | 1 |
| `datacurve/task-task-graph-export` | 145,156 | 125 | 20 | 8 | 1 |
| `datacurve/abs-stepped-slices` | 150,793 | 101 | 28 | 7 | 1 |
| `datacurve/awilix-async-container-initialization` | 171,233 | 73 | 34 | 5 | 1 |
| `datacurve/sql-formatter-bigquery-pipe-formatting` | 162,563 | 80 | 25 | 4 | 1 |
| `datacurve/geo-shapeindex-serialization` | 184,350 | 70 | 30 | 2 | 1 |
| `datacurve/kgateway-consistent-hash-policy` | 166,886 | 86 | 48 | 2 | 1 |
| `datacurve/helm-unified-manifest-stream` | 155,207 | 149 | 43 | 2 | 1 |
| `datacurve/koota-entity-snapshot-rollback` | 147,378 | 68 | 22 | 1 | 1 |
| `datacurve/abs-module-cache-flags` | 137,994 | 111 | 14 | 1 | 1 |

## 正常结束且后续有写入，原始评分为 0（44 条）

| 任务 | 输入峰值 | 首达轮 | 剩余轮数 | 后续写入 | 评分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `datacurve/scriggo-method-declarations` | 258,126 | 48 | 372 | 92 | 0 |
| `datacurve/wasmi-trap-coredumps` | 259,354 | 54 | 438 | 57 | 0 |
| `datacurve/koota-pair-relation-tracking` | 257,749 | 37 | 130 | 52 | 0 |
| `datacurve/katex-multicolumn-array-spans` | 252,155 | 45 | 246 | 52 | 0 |
| `datacurve/boa-hierarchical-evaluation-cancellation` | 252,269 | 51 | 160 | 49 | 0 |
| `datacurve/koota-query-predicates` | 215,101 | 44 | 174 | 49 | 0 |
| `datacurve/koota-composite-trait-aspects` | 257,344 | 52 | 117 | 43 | 0 |
| `datacurve/koota-deferred-mutation-buffer` | 258,426 | 23 | 156 | 39 | 0 |
| `datacurve/optique-conditional-option-dependencies` | 235,601 | 29 | 107 | 33 | 0 |
| `datacurve/yjs-map-conflict-detection` | 258,664 | 55 | 178 | 31 | 0 |
| `datacurve/bandit-structured-nosec-directives` | 247,834 | 65 | 126 | 31 | 0 |
| `datacurve/yaegi-go-embed-directives` | 251,455 | 110 | 154 | 29 | 0 |
| `datacurve/expr-try-catch-errors` | 234,049 | 33 | 119 | 28 | 0 |
| `datacurve/ink-grid-box-layout` | 257,757 | 31 | 173 | 25 | 0 |
| `datacurve/sqlfmt-create-table-ddl-formatting` | 217,769 | 37 | 74 | 21 | 0 |
| `datacurve/obsidian-linter-scoped-ignore-markers` | 232,015 | 52 | 105 | 18 | 0 |
| `datacurve/fastapi-implicit-head-options` | 222,578 | 78 | 81 | 16 | 0 |
| `datacurve/true-myth-iterable-collection-combinators` | 258,138 | 20 | 74 | 15 | 0 |
| `datacurve/kysely-window-grouping-helpers` | 218,364 | 73 | 92 | 15 | 0 |
| `datacurve/kea-atomic-signal-selectors` | 212,727 | 38 | 84 | 15 | 0 |
| `datacurve/testem-bail-on-test-failure` | 204,839 | 79 | 79 | 15 | 0 |
| `datacurve/dateutil-rfc5545-timezone-interop` | 215,929 | 33 | 79 | 14 | 0 |
| `datacurve/cattrs-partial-structuring-recovery` | 184,655 | 71 | 57 | 14 | 0 |
| `datacurve/helm-array-merge-strategies` | 230,175 | 67 | 86 | 13 | 0 |
| `datacurve/quill-shared-toolbar-focus` | 224,474 | 63 | 81 | 12 | 0 |
| `datacurve/csstree-shorthand-expansion-compression` | 232,773 | 49 | 65 | 11 | 0 |
| `datacurve/psd-tools-blend-range-api` | 175,224 | 70 | 50 | 9 | 0 |
| `datacurve/gql-incremental-graphql-delivery` | 195,175 | 83 | 93 | 7 | 0 |
| `datacurve/vitest-duration-sharding` | 192,323 | 108 | 72 | 7 | 0 |
| `datacurve/pest-character-class-coalescing` | 191,918 | 74 | 74 | 7 | 0 |
| `datacurve/prometheus-typed-label-sorting` | 223,539 | 46 | 34 | 6 | 0 |
| `datacurve/eicrud-keyset-pagination-cursor` | 191,974 | 73 | 60 | 6 | 0 |
| `datacurve/bandit-incremental-cache-control` | 181,842 | 130 | 77 | 6 | 0 |
| `datacurve/scc-bounded-memory-spilling` | 171,687 | 53 | 50 | 6 | 0 |
| `datacurve/go-critic-doc-link-checker` | 154,960 | 66 | 41 | 6 | 0 |
| `datacurve/textual-kitty-key-phases` | 152,844 | 64 | 29 | 6 | 0 |
| `datacurve/obsidian-linter-auto-table-of-contents` | 159,158 | 56 | 29 | 4 | 0 |
| `datacurve/textual-richlog-follow-state` | 154,098 | 105 | 27 | 4 | 0 |
| `datacurve/mashumaro-flattened-dataclass-fields` | 236,558 | 64 | 110 | 3 | 0 |
| `datacurve/kcp-go-multiplexed-kcp-streams` | 145,224 | 68 | 13 | 3 | 0 |
| `datacurve/fastapi-deprecation-response-headers` | 151,732 | 75 | 24 | 2 | 0 |
| `datacurve/superjson-error-stack-serialization` | 150,742 | 59 | 12 | 1 | 0 |
| `datacurve/obsidian-linter-link-format-conversion` | 147,848 | 84 | 16 | 1 | 0 |
| `datacurve/prometheus-transactional-reload-status` | 145,053 | 103 | 18 | 1 | 0 |

## 正常结束且后续没有写入（8 条）

| 任务 | 输入峰值 | 首达轮 | 剩余轮数 | 后续写入 | 评分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `datacurve/anko-typed-variable-bindings` | 166,653 | 70 | 24 | 0 | 1 |
| `datacurve/aiomonitor-task-snapshots-diff` | 138,881 | 89 | 7 | 0 | 1 |
| `datacurve/ofetch-per-origin-circuit-breaker` | 138,446 | 66 | 4 | 0 | 0 |
| `datacurve/termenv-preserve-ansi-resets` | 136,512 | 71 | 8 | 0 | 0 |
| `datacurve/claude-code-by-agents-recursive-delegation` | 134,848 | 71 | 6 | 0 | 0 |
| `datacurve/updo-policy-alerting` | 132,336 | 91 | 2 | 0 | 0 |
| `datacurve/opa-rego-rule-profiling` | 132,233 | 113 | 2 | 0 | 0 |
| `datacurve/participle-grammar-conflict-analysis` | 132,121 | 87 | 1 | 0 | 1 |

## 原始运行异常结束（2 条）

| 任务 | 输入峰值 | 首达轮 | 剩余轮数 | 后续写入 | 评分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `datacurve/effect-sse-httpapi-streaming` | 257,709 | 50 | 193 | 21 | 0 |
| `datacurve/langchain-request-coalescing` | 178,457 | 60 | 40 | 9 | 0 |
