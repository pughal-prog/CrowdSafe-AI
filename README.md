# CrowdSafe AI: Crowd Density Monitoring and Stampede Early Warning

Final year project, Dhaanish Chennai College of Engineering (Anna University).

CrowdSafe AI watches CCTV video, estimates how many people are in each zone and how densely they are packed,
forecasts the crowd build-up for the next few minutes, explains its predictions with Grad-CAM heatmaps,
and sends SMS alerts to security staff before a zone becomes dangerous.

**Base paper:** S. R. Alotaibi et al., "Integrating Explainable Artificial Intelligence With Advanced Deep Learning
Model for Crowd Density Estimation in Real-World Surveillance Systems," *IEEE Access*, vol. 13, pp. 20750-20762, 2025,
doi: 10.1109/ACCESS.2025.3529843.

---

## 1. What the system does

```
CCTV / video ──► Preprocessing ──► Density estimation ──► Zone counts and density (persons/m²)
                 (resize, bilateral    (CSRNet: density map,        │
                  filter)               head count)                 ├──► Crowd level: Low / Moderate / High / Critical
                                                                    │     (density thresholds + SE-DenseNet + attention BiGRU)
                                                                    ├──► LSTM forecast of the next 5 to 10 minutes
                                                                    ├──► Grad-CAM explanation (which regions drive the count)
                                                                    └──► Risk engine ──► SMS alert + live web dashboard
```

| Part | File | From |
|---|---|---|
| Bilateral filter preprocessing | `crowdsafe/pipeline/preprocess.py` | Base paper |
| Density map + head count (CSRNet) | `crowdsafe/models/csrnet.py` | Li et al., CVPR 2018 |
| Crowd level classifier (SE-DenseNet + attention BiGRU) | `crowdsafe/models/level_classifier.py` | Base paper |
| Per-zone density in persons/m² | `crowdsafe/pipeline/zones.py` | Our extension |
| LSTM build-up forecaster | `crowdsafe/models/forecaster.py` | Our extension |
| Grad-CAM explanations | `crowdsafe/xai/gradcam.py` | Selvaraju et al., ICCV 2017 |
| Risk engine (alert, escalate, cool-down, clear) | `crowdsafe/pipeline/risk.py` | Our extension |
| SMS alerts (Twilio / Fast2SMS) | `crowdsafe/alerts/sms.py` | Our extension |
| FastAPI server + live dashboard | `crowdsafe/api/server.py`, `dashboard/index.html` | Our extension |

The base paper tunes hyperparameters with the Osprey Optimization Algorithm. This project uses standard training
and leaves that search as future work (a good item for your final report).

## 2. Folder structure

```
CrowdSafe-AI/
├── configs/            default.yaml (real use), demo.yaml (demo video)
├── crowdsafe/          the Python package (models, data, pipeline, alerts, api, xai)
├── dashboard/          index.html (live dashboard, served by the API)
├── scripts/            run, train_*, evaluate, make_demo_video
├── tests/              pytest unit tests
├── weights/            trained models (weights/synthetic/ holds demo-only models)
├── data/               datasets and the demo video
└── logs/               counts.csv and alerts.csv written while monitoring
```

## 3. Setup (Windows laptop with NVIDIA GPU)

```bat
cd CrowdSafe-AI
python -m venv .venv
.venv\Scripts\activate
:: install PyTorch with CUDA first (pick the command for your CUDA version on pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
pytest -q
```

## 4. Run the demo (works right now, no dataset needed)

```bat
python scripts/run.py --config configs/demo.yaml
```

Open **http://localhost:8000**. The demo video shows a calm left entrance and a right gate where the crowd builds up,
surges and then disperses. You will see the zones turn amber, orange and red, the forecast line rise before the
measured line, an SMS alert (printed in the console) and Grad-CAM heatmaps.

> The demo uses models in `weights/synthetic/` that were trained only on generated cartoon crowds.
> They work on the demo video and **not** on real CCTV footage. Train on ShanghaiTech (step 5) for real results.

Regenerate the demo video any time with `python scripts/make_demo_video.py --seconds 90`
(it also writes `demo_crowd_truth.csv` with the true head counts). Check the counts against the truth with
`python scripts/evaluate_demo.py`.

The dashboard needs no internet (Chart.js is bundled in `dashboard/vendor/`), so it works in the review hall.
On a laptop **without** an NVIDIA GPU, set `process_fps: 1` in `configs/demo.yaml`; CSRNet needs about one second
per frame on a CPU.

![Dashboard](docs/dashboard_screenshot.png)

### Results so far (synthetic data only)

These come from the demo-only models in `weights/synthetic/`. Replace them with ShanghaiTech results in your report.

| Model | Metric | Result |
|---|---|---|
| CSRNet (synthetic crops) | validation MAE | 8.7 people (RMSE 14.0) |
| CSRNet on the demo video | zone count MAE | left 13 people, right gate 72 people (counts track the build-up; the gate sign adds a small false count, visible in Grad-CAM) |
| SE-DenseNet + attention BiGRU | 4-level accuracy | 87.5% |
| LSTM forecaster (10 steps ahead) | MAE | 0.221 persons/m² vs 0.340 for a "no change" baseline (35% better) |
| End to end | demo run | HIGH warning about 5 s before the gate reached HIGH; CRITICAL escalation about 1 s before it did |

## 5. Train on real data (ShanghaiTech)

1. Download the **ShanghaiTech crowd counting dataset** (Part A and Part B; search Kaggle for "ShanghaiTech").
   Unzip so you have `ShanghaiTech/part_A/train_data/images/IMG_1.jpg` and
   `ShanghaiTech/part_A/train_data/ground-truth/GT_IMG_1.mat`.
2. Train the density model (starts from ImageNet VGG16 weights):
   ```bat
   python scripts/train_density.py --data D:\datasets\ShanghaiTech --part A --epochs 200 --pretrained --batch 8
   ```
   Part A is dense crowds (festivals, stations); Part B is sparse street scenes. Published CSRNet results are around
   MAE 68 on Part A and MAE 10.6 on Part B, a useful benchmark for your report.
3. Train the crowd level classifier (count bins define low / moderate / high / critical):
   ```bat
   python scripts/train_classifier.py --data D:\datasets\ShanghaiTech --part A --bins 150 400 900 --epochs 60
   ```
4. Train the forecaster. Start with generated build-up curves, then retrain on your own recorded logs:
   ```bat
   python scripts/train_forecaster.py --synthetic --history 20 --horizon 20 --epochs 30
   python scripts/train_forecaster.py --csv logs/counts.csv --step-seconds 30 --history 20 --horizon 20
   ```
5. Evaluate (numbers for your report):
   ```bat
   python scripts/evaluate.py density --data D:\datasets\ShanghaiTech --part A
   python scripts/evaluate.py classifier --data D:\datasets\ShanghaiTech --part A
   python scripts/evaluate.py forecaster --synthetic
   ```

The real-data scripts save to `weights/`, which `configs/default.yaml` uses.

## 6. Use a real camera or your own footage

```bat
python scripts/run.py --config configs/default.yaml --source D:\videos\temple_festival.mp4
python scripts/run.py --config configs/default.yaml --source rtsp://user:password@192.168.1.20:554/stream1
python scripts/run.py --config configs/default.yaml --source 0
```

Edit `zones:` in `configs/default.yaml`. Each zone is a polygon in 0..1 image coordinates plus its real floor area in m².
Measure the area on site (or estimate from floor tiles, gate widths or a site plan). Density in persons/m² is what makes
the levels meaningful across different cameras.

Level thresholds (`levels:`) are in persons/m². Crowd-safety guidance usually treats sustained densities around
4 to 5 persons/m² as dangerous; tune the values with your guide.

## 7. SMS alerts

Default provider is `console` (prints the SMS). To send real SMS, set the provider in the config and put credentials in
environment variables (never in the code):

```bat
:: Fast2SMS (Indian numbers)
set FAST2SMS_API_KEY=your_key
:: or Twilio
set TWILIO_ACCOUNT_SID=...
set TWILIO_AUTH_TOKEN=...
set TWILIO_FROM_NUMBER=+1...
```

Then set `alerts.provider` and `alerts.recipients`, and use **Send test alert** on the dashboard. Check the provider's
current API documentation before going live.

Alert rules (`crowdsafe/pipeline/risk.py`): a zone alerts when its current **or forecast** level reaches `min_level`,
re-alerts only if the level escalates, stays quiet during the cool-down, and clears after a few calm steps.

## 8. API

| Endpoint | What it returns |
|---|---|
| `GET /` | dashboard |
| `GET /api/state` | live JSON: zones, counts, densities, levels, forecasts, classifier output, alerts |
| `GET /api/alerts` | alert history |
| `POST /api/alerts/test` | sends a test SMS |
| `GET /stream/{raw,density,gradcam}.mjpg` | annotated live video |
| `GET /frame/{raw,density,gradcam}.jpg` | latest single frame |
| `WS /ws` | state pushed twice a second |

## 9. Suggested team split

| Module | Owner | Main files |
|---|---|---|
| 1. Data collection and preprocessing | Member 1 | `data/`, `preprocess.py`, `make_demo_video.py`, own footage |
| 2. Density estimation and crowd level model | Member 2 | `csrnet.py`, `level_classifier.py`, `train_density.py`, `train_classifier.py` |
| 3. LSTM forecasting and Grad-CAM | Member 3 | `forecaster.py`, `gradcam.py`, `train_forecaster.py` |
| 4. Alert engine and dashboard | All | `risk.py`, `sms.py`, `server.py`, `index.html` |

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| Dashboard pill says "Density model UNTRAINED" | the weights file in the config does not exist; train or check the path |
| Very slow, video lags | no GPU: lower `process_fps` and `input_width`; check `torch.cuda.is_available()` |
| `cannot open video source` | check the file path or RTSP URL in VLC first; for webcams use `--source 0` |
| Counts far too high or low on real video | the demo weights are synthetic; train on ShanghaiTech, and set each zone's `area_m2` correctly |
| SMS not arriving | dashboard shows "failed": check the API key environment variable and account balance |

## 11. References

1. S. R. Alotaibi et al., IEEE Access, vol. 13, pp. 20750-20762, 2025 (base paper).
2. Y. Li, X. Zhang and D. Chen, "CSRNet," Proc. IEEE CVPR, 2018.
3. Y. Zhang et al., "Single-Image Crowd Counting via Multi-Column CNN" (ShanghaiTech dataset), Proc. IEEE CVPR, 2016.
4. R. R. Selvaraju et al., "Grad-CAM," Proc. IEEE ICCV, 2017.
5. S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," Neural Computation, 1997.
