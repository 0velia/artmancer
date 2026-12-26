## BUG-001: Non-monotonic SeedVR2 progress indicator

- Severity: Minor
- Priority: Low
- Status: OPEN / DEFERRED
- Component: Vulkan / SeedVR2 / GUI Progress
- Release blocker: No

### Observed behavior
During upscaling, the progress indicator jumps backwards:
10% -> 30% -> 10% -> completed.

### Expected behavior
Progress should increase monotonically until completion.

### Suspected cause
Progress callbacks may report individual processing stages
rather than overall job progress. Not yet investigated.

### Impact
Misleading visual progress indication.
No functional failure reported.

### Acceptance criteria
- Progress never decreases during a single job.
- Progress reflects processing stages meaningfully.
- Completion reaches 100%.
- Cancellation and error reporting remain correct.
- Existing CUDA behavior remains unchanged.

### Scheduling
Investigate after PR01, preferably before R02.