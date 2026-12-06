# Results

Reportable numbers only: `vtc` CLI runs at a pushed commit with `git_dirty: false`. Raw records are in `runs/<run id>/` (gitignored). Costs are from the providers' bills where marked, otherwise estimates.

## SWE-bench Verified, 100-instance subset (`configs/tasks/swebench-verified-100.yaml`)

| Run | Model | Level | Render config | Seed | Resolved | Submitted | Context overflow | Run commit | Grade commit | Cost (billed) |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline-l0-paid-s1` | Inkling-2-Mini `:peft:262144`, effort high | L0 (text) | none | 1 | **84/100** | 100 | 0 | `d57e54e0` | `b8f5d85c` | Tinker $7.90, agent sandboxes $2.80, grading $0.36 |

Harness: mini-swe-agent 2.4.6 (bash only, native tool calls, step limit 250, 16,384-token reply cap, past thinking kept), Modal sandboxes on the official SWE-bench images. Grading: swebench 5.0.2's grading steps in Modal sandboxes (`vtc grade`, see `PLAN.md`).

### `baseline-l0-paid-s1` details

- Resolved by repo: astropy 2/4, django 40/46, matplotlib 5/7, psf/requests 1/2, pydata/xarray 4/4, pylint 1/2, pytest 4/4, scikit-learn 7/7, sphinx 7/9, sympy 13/15.
- Unresolved (16): 11 fail only FAIL_TO_PASS tests, 4 only PASS_TO_PASS, 1 both. No grading errors, no empty patches, every patch applied.
- Tokens: prompt 349,562,160 (342,296,832 cached), completion 3,147,710; 7,352 model calls.
- Per instance (median / max): 64 / 195 model calls, peak prompt 56,086.5 / 224,880 tokens, 377.85 / 1,590.1 s wall time. 44 of 100 peaked over 65,530 prompt tokens (the free variant's limit).
