Configuration files are plain JSON (standard library, no extra dependency).
- data.json: dataset source, provenance, lead, paced records, shared-subject map
- labels.json: AAMI N/S/V/F/Q mapping and excluded annotation symbols with reasons
- split.json: patient-level test/validation/train policy
- preprocess.json: filter, window, normalization, RR timing features
- baseline.json / cnn.json: model hyper-parameters
