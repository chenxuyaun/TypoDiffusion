# Sweep Quality Report


**Total items:** 4000
**Noise types:** 5
**Target CR range:** [0.05, 0.2]


## Per Noise Type

| Noise Type | Total | Eligible | Avg CR | Min CR | Max CR | EM Rate | Avg Changed | Recommendation |
|------------|-------|----------|--------|--------|--------|---------|-------------|----------------|
| deletion | 800 | 405 | 0.1997 | 0.0000 | 0.3750 | 0.0088 | 0.00 | [OK] OK |
| homophone | 800 | 458 | 0.1342 | 0.0000 | 0.4000 | 0.1888 | 1.65 | [OK] OK |
| mixed | 800 | 284 | 0.1621 | 0.0000 | 0.6000 | 0.2725 | 1.03 | [OK] OK |
| random_char | 800 | 395 | 0.2176 | 0.0000 | 0.4000 | 0.0100 | 2.65 | [!] Actual CR too high. Lower requested rate or sample narrower range. |
| visual | 800 | 451 | 0.0677 | 0.0000 | 0.3077 | 0.4100 | 0.83 | [OK] OK |

> 1 noise type(s) need attention before annotation sampling.
> - **random_char**: Actual CR too high. Lower requested rate or sample narrower range.
