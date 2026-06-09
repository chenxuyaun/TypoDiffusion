# Sweep Quality Report


**Total items:** 4000
**Noise types:** 5
**Target CR range:** [0.05, 0.2]


## Per Noise Type

| Noise Type | Total | Eligible | Avg CR | Min CR | Max CR | EM Rate | Avg Changed | Recommendation |
|------------|-------|----------|--------|--------|--------|---------|-------------|----------------|
| deletion | 800 | 593 | 0.0785 | 0.0000 | 0.1875 | 0.2587 | 0.00 | [OK] OK |
| homophone | 800 | 209 | 0.0214 | 0.0000 | 0.1538 | 0.7388 | 0.27 | [!] Actual CR too low. Increase requested rate or expand confusion map. |
| mixed | 800 | 170 | 0.0385 | 0.0000 | 0.3333 | 0.7338 | 0.23 | [!] Actual CR too low. Increase requested rate or expand confusion map. |
| random_char | 800 | 592 | 0.0853 | 0.0000 | 0.2000 | 0.2600 | 1.04 | [OK] OK |
| visual | 800 | 4 | 0.0004 | 0.0000 | 0.0909 | 0.9950 | 0.01 | [!] Low eligible sample count. Consider expanding confusion map, adding seed sentences, or relaxing CR range. |

> 3 noise type(s) need attention before annotation sampling.
> - **homophone**: Actual CR too low. Increase requested rate or expand confusion map.
> - **mixed**: Actual CR too low. Increase requested rate or expand confusion map.
> - **visual**: Low eligible sample count. Consider expanding confusion map, adding seed sentences, or relaxing CR range.
