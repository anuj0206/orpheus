# M5.2 Q3 · How many choices per graph launch?

**I recommend keeping A.** B and C reduced the number of CPU submissions by about 74% on the long window. The median INT8 wall times were within 2.3 ms over a roughly 638 ms call. C consistently saved about 3 ms on the short fixture, which ended on the first choice of its final four-choice group.

[Measured summaries](m5-replay.jsonl) · [Graph layout comparison](m5-graphs.md) · [Reproduction driver](graphs.cpp)

## Strategies

All three use the six C2 capacities, Full preparation, identical model weights, a single stream, eager prefill and the same GPU token and stop policy. The CPU checks status every four choices in this trial. A one-step launch does not imply a CPU wait after every token.

| Strategy | How it works | Advantage | Cost |
| --- | --- | --- | --- |
| A, current default | Submit one graph for each decode position. | Simplest scheduling, six graphs, flexible poll interval. | Most CPU submissions. Already queued steps can do unused work after a stop. |
| B, fixed four | Capture four consecutive steps in one larger graph. | Fewer submissions and a statically bounded schedule. | After a stop, remaining steps in the group can run scratch kernels. Larger graphs cost more to prepare. |
| C, bounded WHILE | Launch a GPU loop that reevaluates its condition after each step and runs at most four iterations. | Can skip unused steps immediately after a stop. | Extra condition kernels, counter state and control flow. More complex to test and support. |

B and C each prepare six grouped graphs alongside the six single-step graphs. They use A for tails, groups that would cross a bucket or poll boundary, and tracing. For the timed cases, the short window used 21 groups plus three single launches. The long window used 123 groups plus seven singles. All results include the same decoder work outside the grouped steps.

## Termination and cancellation

NVIDIA documents that a [conditional WHILE node](https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaConditionalNodeParams.html) repeats while its condition stays nonzero. A model-generated EOS alone would be an inadequate bound. The [control kernel](../../src/cuda/kernels/select.cu) initializes the condition on every launch and updates it after each iteration, even if token selection returned early.

- One thread increments a dedicated counter after every iteration, independently of token progression. After four passes it clears the condition. A non-running state, exhausted budget, context limit or invalid bucket position also clears it.
- After each poll the host rejects a still-running state whose step count disagrees with the schedule. Request budget, context capacity and the bulk repetition guard remain in force.
- The [policy test](../../tests/policy.cpp) deliberately leaves token progress at zero and checks that the loop exits in four iterations. It also verifies EOS, nonfinite scores, a smaller budget, capacity limits, a stopped request and counter reset.
- This bounds iterations assuming the kernels complete and the condition update executes. It cannot recover a hung kernel or a broken GPU. The CPU still observes cancellation at poll boundaries. This trial did not test asynchronous cancellation latency, microphone updates or an unrestricted loop.

## Results

Median wall milliseconds on the RTX 4050 Laptop GPU under Windows x64 Release, Balanced power, driver 582.05 and CUDA toolkit 13.4.92. The timing runs were separate from the test suites. The inputs are the two saved M4 encoder windows. Each workload has 12 warmed rounds per strategy. All six execution orders were used twice. Outputs and schedules were checked outside the timed regions.

| Precision | Window | A | B | C | B wins vs A | C wins vs A |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | Short, 85 choices | 93.90 | 93.37 | 91.03 | 9/12 | 12/12 |
| INT8 | Long, 499 choices | 637.57 | 637.13 | 639.37 | 6/12 | 3/12 |
| BF16 | Short, 85 choices | 115.77 | 115.86 | 112.58 | 6/12 | 12/12 |
| BF16 | Long, 499 choices | 752.29 | 752.80 | 752.45 | 4/12 | 4/12 |

CPU graph launches fell from 87 to 24 on short and 499 to 130 on long. Host polls remained at 22 and 125. A and B scheduled three surplus steps on short and one on long. C could skip the remaining work in the final group. Fewer CPU submissions yielded little change in long-window latency. CPU utilization was not separately profiled.

### Control with 64 choices

The budget ends exactly on a poll boundary. No strategy needs to run surplus steps. Median wall milliseconds follow.

| Precision | Prompt | A | B | C |
| --- | --- | ---: | ---: | ---: |
| INT8 | 1 token | 70.16 | 70.11 | 69.98 |
| INT8 | 439 tokens | 108.28 | 108.24 | 108.34 |
| BF16 | 1 token | 85.37 | 85.15 | 84.91 |
| BF16 | 439 tokens | 121.85 | 123.81 | 122.84 |

The small differences here support the explanation that C's short-window saving comes mainly from early stopping. These two fixtures cannot predict the distribution of stops in live sessions.

### Decoder construction

Nine timed constructions per strategy with a resident model and initialized CUDA context, following a warmup construction per strategy. Values include the workspace and all graphs for the selected strategy.

| Precision | A | B | C |
| --- | ---: | ---: | ---: |
| INT8 | 15.03 ms | 43.56 ms | 38.44 ms |
| BF16 | 16.84 ms | 48.88 ms | 46.33 ms |

The [startup and break-even plan](../../ARCHITECTURE.md#decision-3--explicit-execution-with-optional-cuda-graph-replay) tracks cold startup and cumulative time saved versus eager separately. These constructor timings and warmed calls do not measure end-to-end transcription. In the JSONL, nearest-rank p95 is the maximum at these sample counts. Per-step statistics summarize each call's average over useful post-prefill choices.

## Reproduce

Use the [native developer shell](../../docs/development.md), prepared weights and M4 fixtures. Use a CUDA toolkit and driver supporting conditional graphs. This run used the CUDA 13 graph APIs. Run benchmarks without other GPU tests or profilers active.

~~~powershell
cmake --build --preset release
ctest --preset release -R "policy|replay_"
$out = "build/m5"
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($mode in "int8","bf16") {
    $model = "build/piano-$mode.safetensors"
    & build/native/release/orpheus-graphs.exe --replay $model build/m4 |
        Set-Content "$out/$mode-replay.jsonl" -Encoding ascii
    if ($LASTEXITCODE) { throw "Replay benchmark failed" }
    & build/native/release/orpheus-decoder.exe --verify $model build/m4 |
        Set-Content "$out/$mode-verify.jsonl" -Encoding ascii
    if ($LASTEXITCODE) { throw "Reference check failed" }
}
python benchmarks/native/summarize_graphs.py $out --replay |
    Set-Content "$out/replay-summary.jsonl" -Encoding ascii
~~~

The summary reads device metadata from the verification reports. The replay tests check A/B/C token equality, step counts, completed prefixes and stopping behavior for short, long and guarded silence windows, poll intervals 1, 4 and 8, partial budgets and all five interior capacity boundaries.
