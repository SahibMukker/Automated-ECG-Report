# Automated-ECG-Report
 
A Python tool that loads 12-lead ECG recordings, classifies them with a 1D convolutional neural network, and generates a readable diagnostic report with patient metadata. The model is trained on the PTB-XL dataset (Wagner et al., 2022) using the dataset's recommended stratified folds.
 
## Model
 
- **Architecture:** 3-block 1D CNN (Conv1d → BatchNorm → ReLU → pooling), ~47k parameters
- **Input:** 12-lead, 10-second ECG sampled at 500 Hz (shape `12 × 5000`), normalized per lead using mean and standard deviation from the training folds
- **Output:** multi-label prediction over 71 SCP-ECG statements (diagnostic, form, and rhythm), as sigmoid probabilities
- **Training:** `BCEWithLogitsLoss` with class weights (√(negatives / positives), capped at 50), Adam (lr = 1e-3), batch size 64, up to 50 epochs with early stopping on validation macro-AUROC
- **Data split:** folds 1–8 train, fold 9 validation (model selection and threshold tuning), fold 10 test
## Data Format
 
The tool reads PTB-XL records in WFDB format (`.dat` / `.hea` pairs, PhysioNet-compatible). On the first run, the signals are cached as a float32 NumPy file (~5.2 GB) so later runs start in seconds.
 
## Usage
 
1. Download PTB-XL (v1.0.3) from PhysioNet.
2. Set `base_path` in `new_main.py` to the dataset folder.
3. Set `TRAIN = True` to train a new model, or `TRAIN = False` to evaluate the saved checkpoint (`ecg_classifier_folds.pth`).
4. Run:
```bash
python new_main.py
```
 
## Output Details
 
Each run prints:
 
- Test-fold macro-AUROC with a 95% bootstrap confidence interval
- Micro-F1 and macro-F1 at a fixed 0.5 threshold, a global threshold tuned on the validation fold, and per-class thresholds tuned on the validation fold
- The five classes with the lowest test AUROC (full per-class results are saved to `per_class_test_metrics.csv`)
- Patient info (if available): ECG ID, age, height (cm), weight (kg), recording date. Ages above 89, stored as 300 in PTB-XL for privacy, are shown as `>89`.
- ECG diagnostic report: each predicted SCP code with its description and probability (e.g., `NORM: normal ECG (p = 0.95)`), followed by the ground-truth codes. Sinus rhythm (`SR`) is excluded from the report.
## Example Output
 
```
Test macro-AUROC: 0.8706  (95% CI 0.8599-0.8888)
 
Thresholds                          micro-F1  macro-F1
Fixed 0.5                             0.5949    0.2605
Global, val-tuned (0.65)              0.6125    0.2297
Per-class, val-tuned                  0.5814    0.2521
 
Patient Info:
 - ECG ID: 9
 - Age: 55
 - Height: not recorded
 - Weight: 70 kg
 - Recording Date: 1984-12-08 09:44:43
 
ECG Diagnostic Report:
 - NORM: normal ECG (p = 0.95)
 
Ground-truth SCP codes: NORM, SR
```
 
## Evaluation and Known Limitations
 
- All metrics are computed on fold 10, which the model never saw during training or tuning. Macro-AUROC (0.871) is the primary metric because it does not depend on a decision threshold.
- For comparison, the PTB-XL benchmark (Strodthoff et al., 2021) reports macro-AUROC of 0.925 for its best models and 0.849 for a wavelet-feature baseline on the same task and test fold.
- Each output feature of the network sees only ~52 ms of signal, shorter than a normal QRS complex. This likely explains weak results on classes defined by QRS width or beat-to-beat timing, such as IVCD (test AUROC 0.69 despite 630 training examples), 2AVB, and TRIGU.
- Many classes are rare: 21 of 71 have fewer than 10 positives in the validation fold, so their per-class metrics are noisy and macro-F1 (~0.25) is much lower than macro-AUROC.
- Per-class thresholds tuned on the validation fold did not improve F1 on the test fold.
- Results come from a single training run (seed 42).
- A previous version reported micro-F1 of 0.736 computed on the full dataset, including training records. That number is not comparable to the held-out results above.
- This tool is for research and education only and is not intended for clinical use.
## Planned Improvements
 
- Enlarge the receptive field by training on the 100 Hz records and/or adding deeper or dilated convolution blocks
- Learning-rate scheduling to stabilize validation performance
- Ablation study isolating the effects of per-lead normalization and class-weighted loss
- Repeat training across several seeds and report the spread
- Report macro-AUPRC to better reflect performance on rare classes
## Citation
 
Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2022). PTB-XL, a large publicly available electrocardiography dataset (version 1.0.3). PhysioNet. https://doi.org/10.13026/kfzx-aw45
 
Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021). Deep learning for ECG analysis: Benchmarks and insights from PTB-XL. IEEE Journal of Biomedical and Health Informatics, 25(5). https://arxiv.org/abs/2004.13701
 