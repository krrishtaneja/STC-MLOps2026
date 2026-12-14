# Assignment 3 — Canary Rollout and Rollback Plan

## 1. Objective

Safely evaluate a new machine failure prediction model using a staged canary deployment without immediately replacing the existing champion.

- Champion: ai4i-clf Version 3
- Challenger: ai4i-clf Version 4
- Deployment: Containerized FastAPI application
- Traffic routing: Configurable CANARY_PERCENT environment variable

## 2. Rollout stages

| Stage | Champion | Challenger | Action |
|---|---:|---:|---|
| Baseline | 100% | 0% | Establish existing performance |
| Initial canary | 90% | 10% | Evaluate limited traffic |
| Expanded canary | 50% | 50% | Proceed only after approval and successful evaluation |
| Full rollout | 0% | 100% | Promote challenger after final approval |

## 3. Monitoring metrics and rollback thresholds

| Metric | Proposed rollback or halt threshold |
|---|---|
| API error rate | Above 1% |
| p95 latency | Above 1,500 ms at the tested workload |
| p99 latency | Above 2,000 ms |
| Failure-class recall | Below 75% on labeled evaluation data |
| Precision | Below 60% on labeled evaluation data |
| API health | Unhealthy or model loading failure |

These are proposed project-level thresholds based on the local experimental results, not certified industrial safety limits. Latency and error rates should also be compared against the champion under equivalent workloads.

## 4. Actual canary results

The local canary experiment processed 1,000 requests successfully.

- Champion Version 3: 888 requests (88.8%)
- Challenger Version 4: 112 requests (11.2%)
- Failed requests: 0
- Error rate: 0%

The observed distribution is close to the configured 90:10 split.

## 5. Promotion decision

The champion achieved 79.41% recall and 65.06% precision. The challenger achieved 79.41% recall and 54.00% precision.

Although the traffic-routing experiment succeeded, the challenger falls below the proposed precision threshold of 60%. Therefore, it should not be promoted to 50% or 100% traffic.

The recommended decision is to retain Version 3 as champion and return challenger traffic to zero.

## 6. Rollback procedure

Stop the canary container and restart the application with CANARY_PERCENT set to 0. Verify the health endpoint and confirm that subsequent predictions are served only by the champion.

The MLOps engineer performs the rollback. The model owner and operations lead approve any future promotion.

## 7. Safety-critical machines

For safety-critical machinery, use shadow deployment and offline evaluation before considering live traffic. Require approval from qualified safety engineers, independent validation, human oversight, continuous monitoring and fail-safe mechanisms.

Model predictions must not replace certified machine safety controls.

## AI-assistance declaration

ChatGPT assisted with implementation guidance, troubleshooting and documentation. The experiments and recorded results were produced in the participant's local environment.