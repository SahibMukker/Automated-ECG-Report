import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


class ECGClassifier(nn.Module):
    def __init__(self, num_classes):
        super(ECGClassifier, self).__init__()

        self.conv1 = nn.Conv1d(12, 32, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        '''
        Forward pass through the ECGClassifier model.

        Parameters:
            x (torch tensor): Batch of ECG signals with shape (batch_size, 12, 5000)

        Returns:
            torch tensor: Batch of output LOGITS with shape (batch_size, num_classes).
            Apply torch.sigmoid() to get probabilities.
        '''
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        return self.fc(x)


# --------------------------------------------------------------------------
# Class weighting
# --------------------------------------------------------------------------
def compute_pos_weight(train_labels, mode='sqrt', max_weight=50.0):
    '''
    Per-class positive weights for BCEWithLogitsLoss, computed from the
    TRAINING labels only.

    Args:
        train_labels (np.ndarray): (n_train, num_classes) binary matrix
        mode (str): 'linear' -> neg/pos, 'sqrt' -> sqrt(neg/pos) (gentler, usually more stable)
        max_weight (float): cap so ultra-rare classes (e.g. PRC(S), 8 positives) don't dominate the loss

    Returns:
        torch.Tensor: (num_classes,) float32
    '''
    pos = train_labels.sum(axis=0).astype(np.float64)
    neg = train_labels.shape[0] - pos
    ratio = neg / np.clip(pos, 1, None)          # clip avoids divide-by-zero if a class is absent
    if mode == 'sqrt':
        ratio = np.sqrt(ratio)
    ratio = np.clip(ratio, 1.0, max_weight)
    return torch.tensor(ratio, dtype=torch.float32)


# --------------------------------------------------------------------------
# Inference + metrics
# --------------------------------------------------------------------------
@torch.no_grad()
def predict_probability(model, dataloader, device):
    '''
    Run the model over a dataloader and return sigmoid probabilities and targets.

    Returns:
        probs (np.ndarray): (n, num_classes) in [0, 1]
        targets (np.ndarray): (n, num_classes) binary
    '''
    model.eval()
    all_probs, all_targets = [], []
    for inputs, targets in dataloader:
        logits = model(inputs.to(device))
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(targets.numpy())
    return np.vstack(all_probs), np.vstack(all_targets)


def macro_auroc(targets, probs):
    '''
    Macro-averaged AUROC over classes that have both positives and negatives
    in `targets` (AUROC is undefined otherwise).

    Returns:
        macro (float), per_class (np.ndarray with NaN for skipped classes)
    '''
    per_class = np.full(targets.shape[1], np.nan)
    for c in range(targets.shape[1]):
        if 0 < targets[:, c].sum() < targets.shape[0]:
            per_class[c] = roc_auc_score(targets[:, c], probs[:, c])
    return float(np.nanmean(per_class)), per_class


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train_model(model, train_loader, val_loader, device, pos_weight=None,
                num_epochs=50, learning_rate=0.001, patience=10,
                save_path='ecg_classifier_folds.pth', extra_checkpoint=None):
    '''
    Train the ECGClassifier on folds 1-8, select the best epoch by validation
    (fold 9) macro-AUROC, and save that checkpoint.

    Args:
        model (nn.Module): Initialized model
        train_loader (DataLoader): training folds, shuffle=True
        val_loader (DataLoader): validation fold, shuffle=False
        device (torch.device): Training device (CPU/GPU)
        pos_weight (torch.Tensor or None): per-class positive weights for BCEWithLogitsLoss
        num_epochs (int): Maximum number of epochs
        learning_rate (float): Learning rate for Adam
        patience (int): Stop if val macro-AUROC hasn't improved for this many epochs
        save_path (str): Where to save the best checkpoint
        extra_checkpoint (dict or None): extra items to store alongside the weights
            (class names, normalization stats) so inference is self-contained

    Returns:
        dict: training history
    '''
    model.to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight.to(device) if pos_weight is not None else None
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {'train_loss': [], 'val_macro_auroc': []}
    best_auroc, best_epoch, epochs_without_improvement = -np.inf, -1, 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        val_probs, val_targets = predict_probability(model, val_loader, device)
        val_auroc, _ = macro_auroc(val_targets, val_probs)

        history['train_loss'].append(train_loss)
        history['val_macro_auroc'].append(val_auroc)
        print(f"Epoch {epoch + 1:3d} | train loss {train_loss:.4f} | val macro-AUROC {val_auroc:.4f}")

        if val_auroc > best_auroc:
            best_auroc, best_epoch, epochs_without_improvement = val_auroc, epoch + 1, 0
            checkpoint = {'model_state': model.state_dict(), 'best_epoch': best_epoch,
                          'best_val_macro_auroc': best_auroc}
            if extra_checkpoint:
                checkpoint.update(extra_checkpoint)
            torch.save(checkpoint, save_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping: no val improvement for {patience} epochs.")
                break

    print(f"Best epoch {best_epoch} (val macro-AUROC {best_auroc:.4f}) saved to {save_path}")
    return history