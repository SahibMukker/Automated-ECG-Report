import os
import ast
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score
import wfdb
from ecg_model_architecture import (ECGClassifier, compute_pos_weight, predict_probability,
                                    macro_auroc, train_model)

#---------Config---------------
base_path = 'C:/Users/Sahib Mukker/Documents/Coding/Projects/4. Automated ECG Report/Automated-ECG-Report/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(SCRIPT_DIR, 'ptbxl_signals_500hz_float32.npy')   # ~5.2 GB on disk, built once
CHECKPOINT_PATH = os.path.join(SCRIPT_DIR, 'ecg_classifier_folds.pth')
TRAIN = False                                     # set False to only evaluate an existing checkpoint
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = list(range(1, 9)), 9, 10
POS_WEIGHT_MODE, POS_WEIGHT_CAP = 'sqrt', 50.0
BATCH_SIZE, NUM_EPOCHS, LR, PATIENCE = 64, 50, 1e-3, 10
SEED = 42
MIN_VAL_POS = 10        # classes with fewer val positives than this use the global threshold
N_BOOTSTRAP = 200       # resamples for the test macro-AUROC 95% confidence interval


#---------ECG Dataset (per-lead normalization applied on the fly)---------------
class ECGDataset(Dataset):
    def __init__(self, signals, labels, indices, lead_mean, lead_std):
        '''
        Args:
            signals (np.ndarray or memmap): (N, 12, 5000) float32, all records
            labels (np.ndarray): (N, num_classes) binary, all records
            indices (np.ndarray): row indices belonging to this split
            lead_mean, lead_std (np.ndarray): (12,) stats computed on the TRAINING split
        '''
        self.signals = signals
        self.labels = labels
        self.indices = np.asarray(indices)
        self.lead_mean = lead_mean.reshape(12, 1).astype(np.float32)
        self.lead_std = lead_std.reshape(12, 1).astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x = (np.asarray(self.signals[idx], dtype=np.float32) - self.lead_mean) / self.lead_std
        return torch.from_numpy(x), torch.from_numpy(self.labels[idx].astype(np.float32))


#---------Signal loading + caching---------------
def build_signal_cache(df, base_path, cache_path, desired_fs=500):
    '''
    Read every record once with wfdb and store it as a float32 (N, 12, 5000) .npy file,
    so later runs load in seconds and don't need ~10 GB of RAM.

    Returns:
        signals (np.memmap), valid (np.ndarray[bool]) marking records that loaded correctly
    '''
    valid_path = cache_path.replace('.npy', '_valid.npy')
    if os.path.exists(cache_path) and os.path.exists(valid_path):
        return np.load(cache_path, mmap_mode='r'), np.load(valid_path)

    signals = np.lib.format.open_memmap(cache_path, mode='w+', dtype=np.float32,
                                        shape=(len(df), 12, 5000))
    valid = np.zeros(len(df), dtype=bool)
    for i, path in enumerate(df['filename_hr']):
        try:
            record = wfdb.rdrecord(os.path.join(base_path, path))
            if record.fs == desired_fs and record.p_signal.shape == (5000, 12):
                signals[i] = record.p_signal.T.astype(np.float32)
                valid[i] = True
        except Exception as e:
            print(f"Failed to load {path}: {e}")
        if (i + 1) % 2000 == 0:
            print(f"  cached {i + 1}/{len(df)} records")
    signals.flush()
    np.save(valid_path, valid)
    return np.load(cache_path, mmap_mode='r'), valid


def compute_lead_stats(signals, indices, chunk=1000):
    '''Per-lead mean/std over all time points of the given (training) records, streamed in chunks.'''
    total, total_sq, count = np.zeros(12), np.zeros(12), 0
    for start in range(0, len(indices), chunk):
        block = np.asarray(signals[np.sort(indices[start:start + chunk])], dtype=np.float64)
        total += block.sum(axis=(0, 2))
        total_sq += (block ** 2).sum(axis=(0, 2))
        count += block.shape[0] * block.shape[2]
    mean = total / count
    std = np.sqrt(total_sq / count - mean ** 2)
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


THRESHOLD_GRID = np.linspace(0.05, 0.95, 19)


def tune_global_threshold(targets, probs, grid=THRESHOLD_GRID):
    '''Single threshold shared by all classes that maximizes MICRO-F1 on the validation fold.'''
    f1s = [f1_score(targets, probs >= t, average='micro', zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def tune_thresholds(targets, probs, fallback, min_pos=MIN_VAL_POS, grid=THRESHOLD_GRID):
    '''
    Per-class threshold that maximizes that class's F1 on the validation fold.
    Classes with fewer than `min_pos` validation positives keep `fallback`
    (tuning on 1-3 positives just overfits to those few records).
    '''
    thresholds = np.full(targets.shape[1], fallback, dtype=np.float32)
    for c in range(targets.shape[1]):
        if targets[:, c].sum() < min_pos:
            continue
        f1s = [f1_score(targets[:, c], probs[:, c] >= t, zero_division=0) for t in grid]
        thresholds[c] = grid[int(np.argmax(f1s))]
    return thresholds


def bootstrap_macro_auroc(targets, probs, n_boot=N_BOOTSTRAP, seed=SEED):
    '''95% CI for macro-AUROC by resampling test records with replacement.'''
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(targets), len(targets))
        scores.append(macro_auroc(targets[idx], probs[idx])[0])
    return np.percentile(scores, [2.5, 97.5])


#---------Report helpers---------------
def loading_diagnostic_map(csv_path='scp_statements.csv'):
    '''
    Load diagnostic labels from SCP Statements

    Returns:
        Dictionary: contains the code (ex. 'NORM') and the associated disease description
    '''
    df = pd.read_csv(csv_path, index_col=0)   # first column is the SCP code
    return df['description'].to_dict()


def generating_ecg_report(predicted_labels, patient_info=None, diag_map=None):
    '''
    Creates a report based on model predictions and patient info if available

    Args:
        predicted_labels (list): List of (code, probability) tuples, e.g. [('LAFB', 0.91)]
        patient_info (dictionary): Dictionary of patient metadata
        diag_map (dictionary): Dictionary map of label -> description

    Returns:
        str: Formatted textual report
    '''
    if diag_map is None:
        diag_map = loading_diagnostic_map()

    report = ''

    if patient_info:
        report += 'Patient Info:\n'
        for k, v in patient_info.items():
            report += f' - {k}: {v}\n'
        report += '\n'

    report += 'ECG Diagnostic Report:\n'

    if not predicted_labels:
        report += ' - No diagnostic abnormalities detected.\n'
    else:
        for label, prob in predicted_labels:
            description = diag_map.get(label, 'No description available.')
            report += f' - {label}: {description} (p = {prob:.2f})\n'

    return report


def format_value(v, unit=''):
    return 'not recorded' if pd.isna(v) else f'{v:g}{unit}' if isinstance(v, (int, float)) else str(v)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    #---------Load and preprocess metadata---------------
    print('\n--- Loading and Preprocessing Metadata ---\n')
    df = pd.read_csv(os.path.join(base_path, 'ptbxl_database.csv'))
    df['scp_codes'] = df['scp_codes'].apply(ast.literal_eval)
    df['diagnostic_codes'] = df['scp_codes'].apply(lambda x: list(x.keys()))

    mlb = MultiLabelBinarizer()
    labels = mlb.fit_transform(df['diagnostic_codes']).astype(np.float32)
    print(f'{len(df)} records, {labels.shape[1]} SCP statements')

    #---------Load ECG signals---------------
    print('\n--- Loading ECG Signals ---\n')
    signals, valid = build_signal_cache(df, base_path, CACHE_PATH)
    print(f'{valid.sum()} / {len(valid)} records loaded')

    #---------Fold split (PTB-XL recommended)---------------
    folds = df['strat_fold'].values
    train_idx = np.where(np.isin(folds, TRAIN_FOLDS) & valid)[0]
    val_idx = np.where((folds == VAL_FOLD) & valid)[0]
    test_idx = np.where((folds == TEST_FOLD) & valid)[0]
    print(f'train {len(train_idx)} | val {len(val_idx)} | test {len(test_idx)}')

    #---------Per-lead normalization (training stats only)---------------
    print('\n--- Computing Per-Lead Normalization Stats ---\n')
    if not TRAIN and os.path.exists(CHECKPOINT_PATH):
        ckpt = torch.load(CHECKPOINT_PATH, map_location='cpu')
        lead_mean, lead_std = ckpt['lead_mean'].numpy(), ckpt['lead_std'].numpy()
    else:
        lead_mean, lead_std = compute_lead_stats(signals, train_idx)
    print('lead mean (mV):', np.round(lead_mean, 4))
    print('lead std  (mV):', np.round(lead_std, 4))

    train_ds = ECGDataset(signals, labels, train_idx, lead_mean, lead_std)
    val_ds = ECGDataset(signals, labels, val_idx, lead_mean, lead_std)
    test_ds = ECGDataset(signals, labels, test_idx, lead_mean, lead_std)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ECGClassifier(num_classes=labels.shape[1])

    #---------Train (folds 1-8, model selection on fold 9)---------------
    if TRAIN:
        print('\n--- Training Model ---\n')
        pos_weight = compute_pos_weight(labels[train_idx], mode=POS_WEIGHT_MODE,
                                        max_weight=POS_WEIGHT_CAP)
        top = torch.topk(pos_weight, 5)
        print('largest pos_weights:', [(mlb.classes_[i], round(float(w), 1))
                                       for w, i in zip(top.values, top.indices)])
        train_model(model, train_loader, val_loader, device, pos_weight=pos_weight,
                    num_epochs=NUM_EPOCHS, learning_rate=LR, patience=PATIENCE,
                    save_path=CHECKPOINT_PATH,
                    extra_checkpoint={'classes': list(mlb.classes_),
                                      'lead_mean': torch.from_numpy(lead_mean),
                                      'lead_std': torch.from_numpy(lead_std)})

    #---------Load best checkpoint---------------
    print('\n--- Loading Model ---\n')
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    assert ckpt['classes'] == list(mlb.classes_), 'Label order differs from checkpoint'
    model.load_state_dict(ckpt['model_state'])
    model.to(device)

    #---------Tune thresholds on validation fold---------------
    val_probs, val_targets = predict_probability(model, val_loader, device)
    global_threshold = tune_global_threshold(val_targets, val_probs)
    thresholds = tune_thresholds(val_targets, val_probs, fallback=global_threshold)
    n_tuned = int((val_targets.sum(axis=0) >= MIN_VAL_POS).sum())
    print(f'Global threshold (max val micro-F1): {global_threshold:.2f}')
    print(f'Per-class thresholds tuned for {n_tuned}/{len(thresholds)} classes '
          f'(rest use the global threshold)')

    #---------Evaluate on held-out test fold (fold 10)---------------
    print('\n--- Evaluating Model on Test Fold ---\n')
    test_probs, test_targets = predict_probability(model, test_loader, device)
    test_macro_auroc, per_class_auroc = macro_auroc(test_targets, test_probs)
    ci_low, ci_high = bootstrap_macro_auroc(test_targets, test_probs)

    def f1(th, avg):
        return f1_score(test_targets, test_probs >= th, average=avg, zero_division=0)

    print(f'Test macro-AUROC: {test_macro_auroc:.4f}  (95% CI {ci_low:.4f}-{ci_high:.4f})\n')
    print(f'{"Thresholds":<34}{"micro-F1":>10}{"macro-F1":>10}')
    print(f'{"Fixed 0.5":<34}{f1(0.5, "micro"):>10.4f}{f1(0.5, "macro"):>10.4f}')
    print(f'{f"Global, val-tuned ({global_threshold:.2f})":<34}'
          f'{f1(global_threshold, "micro"):>10.4f}{f1(global_threshold, "macro"):>10.4f}')
    print(f'{"Per-class, val-tuned":<34}{f1(thresholds, "micro"):>10.4f}{f1(thresholds, "macro"):>10.4f}')

    per_class = pd.DataFrame({
        'scp_code': mlb.classes_,
        'n_train_pos': labels[train_idx].sum(axis=0).astype(int),
        'n_val_pos': val_targets.sum(axis=0).astype(int),
        'n_test_pos': test_targets.sum(axis=0).astype(int),
        'test_auroc': per_class_auroc,
        'threshold': thresholds,
    }).sort_values('test_auroc')
    per_class.to_csv('per_class_test_metrics.csv', index=False)
    print('\nWorst 5 classes by test AUROC:\n', per_class.head(5).to_string(index=False))

    #---------Generate Report for an Example Test Record---------------
    print('\n--- Generating Report for an Example Prediction ---\n')
    example_pos = 0                              # position within the test fold
    row = test_idx[example_pos]                  # row in df / signals / labels
    example_probs = test_probs[example_pos]
    excluded_labels = {'SR'}  # Add more codes here if needed
    predicted_labels = [
        (mlb.classes_[i], float(example_probs[i]))
        for i in np.argsort(-example_probs)
        if example_probs[i] >= thresholds[i] and mlb.classes_[i] not in excluded_labels
    ]

    age = df.iloc[row]['age']
    patient_info = {
        'ECG ID': int(df.iloc[row]['ecg_id']),
        'Age': '>89' if age == 300 else format_value(age),   # PTB-XL stores ages >89 as 300
        'Height': format_value(df.iloc[row]['height'], ' cm'),
        'Weight': format_value(df.iloc[row]['weight'], ' kg'),
        'Recording Date': df.iloc[row]['recording_date'],
    }
    true_labels = [mlb.classes_[i] for i in np.where(labels[row] == 1)[0]]

    diag_map = loading_diagnostic_map(csv_path=os.path.join(base_path, 'scp_statements.csv'))
    report = generating_ecg_report(predicted_labels, patient_info=patient_info, diag_map=diag_map)

    print('\n--- Generated ECG Report ---\n')
    print(report)
    print('Ground-truth SCP codes:', ', '.join(true_labels))


if __name__ == '__main__':
    main()