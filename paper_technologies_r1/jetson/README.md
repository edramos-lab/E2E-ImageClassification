# Measurements on the Jetson Orin Nano (December 2026)

All sessions use the locked models of seed 42. ENG is the folder with their ONNX files, their FP16 engines, and `trt_g.py`, the script that
builds, times, and evaluates an engine. The sessions run one after the other, and nothing else uses the GPU meanwhile.

| Session | Command | Result |
|---|---|---|
| Calibration images (workstation) | `python3 prep_calib.py CALIB` | 128 training images of each run (32 per class), with the checkpoint hash checked |
| INT8 engines | `sh int8_locked.sh CALIB ENG` | `ENG/int8_locked/summary.csv` |
| Power modes and continuous run | `sh power_modes.sh --yes-change-power-mode --dir ENG 15W 25W MAXN_SUPER` (`--dry-run` shows the plan) | `ENG/power_modes_<date>/`: `summary.csv`, `long_windows.csv`, `long_per_second.csv` |
| Complete requests (client, inference API, server) | `sh serve_prototype.sh DIR TEST_DIR` (`--dry-run` makes the checks only) | `DIR/prototype_<date>/client/<run>/`: `requests.csv`, `summary.json` |

- `power_modes.sh` changes only the power mode and restores the starting mode at the end, after an error, and after Ctrl-C. A mode that needs a
  restart of the device is skipped. That is the case of 7 W, which switches off two CPU cores and some GPU units.
- **A change of power mode also resets the clocks.** If they were fixed at their maximum (`jetson_clocks`), they are not after this script, although
  the power mode is the starting one. Note the clocks before running it (`scaling_min_freq` of the CPU, `min_freq` of the GPU).
- `serve_prototype.sh` starts a temporary copy of the inference server and of the inference API that the prototype runs on this device, on ports of
  the device itself and with a model folder and a database of its own, and removes both at the end. The web application of the prototype (login,
  audit trail) and the link between its two devices are not included.
- `end_to_end.py` is the client. It sends one request at a time and times each stage. The latencies of the article come from the runs without
  `--metrics-url`, because reading the counters of the server adds requests between the measurements.
- The CPU and the GPU share the memory. CUDA sometimes fails to start while the file cache is large, so the scripts release the cached copies of
  their own files (`release_cache.py`) and repeat a step up to four times. Every repetition is written to the log.
