# Dataset card: SisFall

## Intended use

Research prototype for binary classification of prerecorded inertial sensor windows (`fall` / `non_fall`). Not for clinical, emergency, or safety-critical deployment.

## Source and provenance

- Dataset: SisFall: A Fall and Movement Dataset.
- Paper: Angela Sucerquia, José David López, Jesús Francisco Vargas-Bonilla, *Sensors* 17(1), 198 (2017), DOI 10.3390/s17010198.
- Article / dataset description: https://pmc.ncbi.nlm.nih.gov/articles/PMC5298771/
- Original project download page reported by previous public references: http://sistemic.udea.edu.co/en/investigacion/proyectos/english-falls/ . Current availability is not guaranteed; public repositories have reported that the link is broken. Consult the paper and contact the authors if needed.
- The article is published under Creative Commons Attribution (CC BY); this does not automatically establish the redistribution terms for every dataset archive. Review archive-specific terms and do not commit the raw data here.
- Download date, archive filename/version, archive checksum, and exact terms: **not recorded yet** because no archive was present in this environment. Fill these fields after obtaining the data.

## Known dataset context

The publication describes recordings from a waist-mounted device with two triaxial accelerometers (ADXL345 and MMA8451Q) and a triaxial gyroscope (ITG3200), sampled at 200 Hz. It includes activities of daily living and simulated falls from participants across age groups. The original paper reports 38 participants and warns that performance can vary substantially for elderly participants. These are simulated, staged trials, not a prospective clinical cohort.

## Local adapter assumptions that must be verified

- Filename pattern accepted by the adapter: `Dxx_SAxx_Rxx.txt` / `Fxx_SAxx_Rxx.txt`, with participant IDs `SAxx` or `SExx`.
- Each row expected to contain nine comma-separated integer values.
- `Dxx` is treated as ADL/non-fall; `Fxx` as fall. Entire trial labels are applied to windows. No event onset/offset is inferred.
- `configs/data.yaml` currently selects raw columns 0–2 (assumed ADXL345 xyz) and 6–8 (assumed ITG3200 xyz), with conversion factors 1/256 g/count and 1/14.375 degrees/second/count. Verify against the included SisFall readme/hardware details and actual files before a scientific run. The inspector reports observed structure but cannot prove sensor identity from numeric values alone.
- The parser does not silently guess when the expected column count is absent. `channel_indices`, scale factors, sampling rate, and units are configurable.

## Missing information to complete after download

- Exact archive/version, retrieval date and checksum.
- Actual participant and trial counts observed by `scripts/inspect_dataset.py`.
- Actual column distributions, malformed row count, skipped files and any deviations from assumptions.
- Applicable archive license / attribution obligations.

## Ethical and statistical cautions

Falls are simulated. Overlapping windows from the same recording are correlated. Subject-wise splits reduce participant leakage, but trial-level weak labels and a limited participant population constrain generalization. Do not make clinical readiness claims.
