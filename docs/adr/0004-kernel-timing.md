# ADR-0004: time paired native dispatches

**Status:** accepted

An isolated benchmark uses a verified baseline and verified candidates. It checks executable and module
hashes and the device identity before accepting samples. The negative control must have failed numerically.

Record two command lists on one queue. Allocate and populate buffers before timing. Warm up with two
ABBA blocks. Record each dispatch in subsequent blocks, production first and last. Use kernel event
timestamps for GPU duration and a host clock around submission. Do not add the two times.

For each workload use the median GPU duration per arm. Aggregate speedup is the sum of weighted production
times divided by the sum of weighted candidate times. A production self-comparison measures baseline noise.

The following thresholds are decision rules. Relative spread is median absolute deviation divided by
the median. Each workload's noise allowance is the largest of 1%, the absolute self-comparison speedup
departure from one and three times the largest relative spread across the four arms. Flag a spread above
5% or a speedup below one by more than both 3% and the noise allowance.

Weight the allowances by weighted production time. Use the larger of that mean and the aggregate
self-comparison departure from one. A candidate must beat one by more than this margin without any
flags in two independent trials. The fastest such candidate in the second trial qualifies for model
validation. Otherwise keep production.
