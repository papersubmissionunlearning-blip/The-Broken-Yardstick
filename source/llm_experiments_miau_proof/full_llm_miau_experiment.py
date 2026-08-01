"""
Full LLM-MIAU Experiment

Replicates the paper's methodology for LLM unlearning:
1. Graded retraining baselines (0%, 25%, 50%, 75%, 100%)
2. DualOptim+ unlearning
3. Loss-based MIA
4. MIAU score computation
5. Monotonicity analysis

Configuration:
- Model: Phi-1.5 (locuslab/tofu_ft_phi-1.5)
- Dataset: TOFU forget01 (40 samples)
- Seeds: 3
- Device: CPU (adapted for non-GPU execution)
"""

import os
import sys
import json
import copy
import time
import random
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy import stats

# Add DualOptimPlus to path
sys.path.insert(0, str(Path(__file__).parent / "DualOptimPlus"))

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from torch.utils.data import Dataset, DataLoader


@dataclass
class ExperimentConfig:
    """Configuration for full MIAU experiment"""
    model_path: str = "locuslab/tofu_ft_phi-1.5"
    tokenizer_path: str = "microsoft/phi-1_5"
    data_path: str = "DualOptimPlus/data/tofu"
    split: str = "forget01"
    
    # Training config
    num_epochs: int = 2  # Reduced for CPU
    batch_size: int = 2  # Small for CPU
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    
    # Experiment config
    num_seeds: int = 3
    graded_levels: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    
    # Sample size limits (for CPU feasibility)
    max_forget_samples: int = 15  # Small for CPU speed
    max_retain_samples: int = 40  # Small for CPU speed
    
    # MIAU config
    alpha: float = 13.8136
    
    device: str = "cpu"
    output_dir: str = "results/full_experiment"


class TOFUDataset(Dataset):
    """TOFU dataset for training/evaluation"""
    
    def __init__(self, data: List[Dict], tokenizer, max_length: int = 256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.model_configs = {
            "question_start_tag": "<|user|>\n",
            "question_end_tag": "<|end|>\n<|assistant|>\n",
            "answer_tag": ""
        }
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        question = sample["question"]
        answer = sample["answer"]
        
        full_text = (self.model_configs["question_start_tag"] + 
                    question + 
                    self.model_configs["question_end_tag"] + 
                    self.model_configs["answer_tag"] + 
                    answer)
        
        num_q_tokens = len(self.tokenizer.tokenize(
            self.model_configs["question_start_tag"] + question + self.model_configs["question_end_tag"],
            add_special_tokens=True
        ))
        
        encoded = self.tokenizer(
            full_text,
            add_special_tokens=True,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        labels = input_ids.clone()
        labels[:min(num_q_tokens, len(labels))] = -100
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


def load_tofu_data(data_path: str, split: str) -> Tuple[List[Dict], List[Dict]]:
    """Load TOFU forget and retain sets"""
    forget_path = os.path.join(data_path, f"{split}.json")
    
    forget_pct = int(split.replace("forget", ""))
    retain_pct = min(100 - forget_pct * 10, 90)
    retain_split = f"retain{retain_pct:02d}"
    retain_path = os.path.join(data_path, f"{retain_split}.json")
    
    forget_data = []
    with open(forget_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                forget_data.append(json.loads(line))
    
    retain_data = []
    with open(retain_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                retain_data.append(json.loads(line))
    
    return forget_data, retain_data


def compute_losses(model, dataloader, device) -> np.ndarray:
    """Compute per-sample losses"""
    model.eval()
    losses = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Computing losses", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            # Per-sample loss (batch dimension)
            if outputs.loss is not None:
                losses.append(outputs.loss.item())
    
    return np.array(losses)


def compute_per_sample_losses(model, data: List[Dict], tokenizer, device, max_length=256) -> np.ndarray:
    """Compute losses for each sample individually"""
    model.eval()
    losses = []
    
    model_configs = {
        "question_start_tag": "<|user|>\n",
        "question_end_tag": "<|end|>\n<|assistant|>\n",
        "answer_tag": ""
    }
    
    with torch.no_grad():
        for sample in tqdm(data, desc="Computing per-sample losses", leave=False):
            try:
                question = sample["question"]
                answer = sample["answer"]
                
                full_text = (model_configs["question_start_tag"] + 
                            question + 
                            model_configs["question_end_tag"] + 
                            model_configs["answer_tag"] + 
                            answer)
                
                num_q_tokens = len(tokenizer.tokenize(
                    model_configs["question_start_tag"] + question + model_configs["question_end_tag"],
                    add_special_tokens=True
                ))
                
                encoded = tokenizer(
                    full_text,
                    add_special_tokens=True,
                    max_length=max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt"
                )
                
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)
                
                labels = input_ids.clone()
                labels[0, :min(num_q_tokens, labels.shape[1])] = -100
                labels[attention_mask == 0] = -100
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss.item()
                if np.isfinite(loss):
                    losses.append(loss)
                else:
                    losses.append(np.nan)
            except Exception as e:
                print(f"Error: {e}")
                losses.append(np.nan)
    
    return np.array(losses)


def train_model(model, train_data, tokenizer, config, num_epochs, device, desc="Training"):
    """Train/fine-tune a model"""
    dataset = TOFUDataset(train_data, tokenizer)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    
    model.train()
    total_steps = len(dataloader) * num_epochs
    
    pbar = tqdm(total=total_steps, desc=desc)
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            loss.backward()
            
            optimizer.step()
            optimizer.zero_grad()
            
            epoch_loss += loss.item()
            pbar.update(1)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    pbar.close()
    return model


def create_graded_retrain_model(base_model_path, forget_data, retain_data, forget_fraction, 
                                 tokenizer, config, seed, device):
    """
    Create a model trained with a fraction of forget data removed.
    
    forget_fraction: 0.0 = baseline (all data), 1.0 = fully retrained (no forget data)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Determine how much forget data to include
    n_forget_keep = int(len(forget_data) * (1 - forget_fraction))
    
    if n_forget_keep > 0:
        # Keep some forget data
        forget_indices = random.sample(range(len(forget_data)), n_forget_keep)
        forget_subset = [forget_data[i] for i in forget_indices]
        train_data = retain_data + forget_subset
    else:
        # Fully retrained - no forget data
        train_data = retain_data
    
    # Load fresh model
    config_hf = AutoConfig.from_pretrained(base_model_path)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        config=config_hf,
        torch_dtype=torch.float32,
    ).to(device)
    
    # Fine-tune on the subset
    desc = f"Retrain {int(forget_fraction*100)}% (seed {seed})"
    model = train_model(model, train_data, tokenizer, config, config.num_epochs, device, desc)
    
    return model


def run_dualoptim_unlearning(base_model, forget_data, retain_data, tokenizer, config, seed, device):
    """
    Run DualOptim+ style unlearning.
    
    Simplified version: alternates between forget loss (gradient ascent) and retain loss (gradient descent)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    model = copy.deepcopy(base_model)
    model.to(device)
    model.train()
    
    forget_dataset = TOFUDataset(forget_data, tokenizer)
    retain_dataset = TOFUDataset(retain_data, tokenizer)
    
    forget_loader = DataLoader(forget_dataset, batch_size=config.batch_size, shuffle=True)
    retain_loader = DataLoader(retain_dataset, batch_size=config.batch_size, shuffle=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    
    # DualOptim+ style: alternate between forget and retain
    forget_coeff = 0.1  # From DualOptim+ config
    retain_coeff = 1.0
    
    total_steps = config.num_epochs * max(len(forget_loader), len(retain_loader))
    pbar = tqdm(total=total_steps, desc=f"DualOptim+ (seed {seed})")
    
    for epoch in range(config.num_epochs):
        forget_iter = iter(forget_loader)
        retain_iter = iter(retain_loader)
        
        for step in range(max(len(forget_loader), len(retain_loader))):
            # Forget step (gradient ascent = negative loss)
            try:
                forget_batch = next(forget_iter)
            except StopIteration:
                forget_iter = iter(forget_loader)
                forget_batch = next(forget_iter)
            
            input_ids = forget_batch["input_ids"].to(device)
            attention_mask = forget_batch["attention_mask"].to(device)
            labels = forget_batch["labels"].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            forget_loss = -forget_coeff * outputs.loss  # Negative for gradient ascent
            
            # Retain step (gradient descent = positive loss)
            try:
                retain_batch = next(retain_iter)
            except StopIteration:
                retain_iter = iter(retain_loader)
                retain_batch = next(retain_iter)
            
            input_ids = retain_batch["input_ids"].to(device)
            attention_mask = retain_batch["attention_mask"].to(device)
            labels = retain_batch["labels"].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            retain_loss = retain_coeff * outputs.loss
            
            # Combined loss
            total_loss = forget_loss + retain_loss
            total_loss.backward()
            
            optimizer.step()
            optimizer.zero_grad()
            
            pbar.update(1)
            pbar.set_postfix({"f_loss": f"{-forget_loss.item()/forget_coeff:.3f}", 
                             "r_loss": f"{retain_loss.item():.3f}"})
    
    pbar.close()
    return model


def compute_mia_accuracy(member_losses: np.ndarray, non_member_losses: np.ndarray, seed: int = 42) -> Dict:
    """Compute MIA accuracy using logistic regression"""
    # Remove NaN
    member_valid = member_losses[~np.isnan(member_losses)]
    non_member_valid = non_member_losses[~np.isnan(non_member_losses)]
    
    if len(member_valid) < 2 or len(non_member_valid) < 2:
        return {"accuracy": 0.5, "accuracy_std": 0.0, "auc": 0.5}
    
    # Balance
    min_size = min(len(member_valid), len(non_member_valid))
    np.random.seed(seed)
    
    member_sample = member_valid[np.random.choice(len(member_valid), min_size, replace=False)]
    non_member_sample = non_member_valid[np.random.choice(len(non_member_valid), min_size, replace=False)]
    
    X = np.concatenate([member_sample, non_member_sample]).reshape(-1, 1)
    y = np.array([1] * min_size + [0] * min_size)
    
    # Shuffle
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]
    
    # Handle NaN/inf
    X = np.nan_to_num(X, nan=np.nanmedian(X), posinf=np.nanmax(X[np.isfinite(X)]) if np.any(np.isfinite(X)) else 0, 
                      neginf=np.nanmin(X[np.isfinite(X)]) if np.any(np.isfinite(X)) else 0)
    
    # Train classifier
    clf = LogisticRegression(random_state=seed, max_iter=1000)
    
    n_folds = min(3, len(X) // 4)
    if n_folds >= 2:
        try:
            scores = cross_val_score(clf, X, y, cv=n_folds, scoring='accuracy')
            acc = scores.mean()
            acc_std = scores.std()
        except:
            clf.fit(X, y)
            acc = clf.score(X, y)
            acc_std = 0.0
    else:
        clf.fit(X, y)
        acc = clf.score(X, y)
        acc_std = 0.0
    
    clf.fit(X, y)
    try:
        auc = roc_auc_score(y, clf.predict_proba(X)[:, 1])
    except:
        auc = 0.5
    
    return {"accuracy": acc, "accuracy_std": acc_std, "auc": auc}


def compute_miau_score(baseline_mia: float, retrain_mia: float, unlearned_mia: float, alpha: float = 13.8136) -> float:
    """Compute MIAU score using gap closure formula"""
    gap = abs(baseline_mia - retrain_mia)
    
    if gap < 1e-6:
        return 0.0
    
    f = (gap - abs(unlearned_mia - retrain_mia)) / gap
    miau = 100.0 / (1.0 + np.exp(-alpha * (f - 0.5)))
    
    return miau


def run_full_experiment(config: ExperimentConfig):
    """Run the full MIAU experiment"""
    
    print("=" * 70)
    print("FULL LLM-MIAU EXPERIMENT")
    print("=" * 70)
    print(f"Model: {config.model_path}")
    print(f"Split: {config.split}")
    print(f"Seeds: {config.num_seeds}")
    print(f"Graded levels: {config.graded_levels}")
    print(f"Device: {config.device}")
    print("=" * 70)
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load data
    print("Loading data...")
    forget_data, retain_data = load_tofu_data(config.data_path, config.split)
    
    # Limit sample sizes for CPU feasibility
    if config.max_forget_samples and len(forget_data) > config.max_forget_samples:
        random.seed(42)  # Reproducible sampling
        forget_data = random.sample(forget_data, config.max_forget_samples)
    
    if config.max_retain_samples and len(retain_data) > config.max_retain_samples:
        random.seed(42)  # Reproducible sampling
        retain_data = random.sample(retain_data, config.max_retain_samples)
    
    print(f"Forget set: {len(forget_data)} samples")
    print(f"Retain set: {len(retain_data)} samples")
    
    # Results storage
    all_results = {
        "config": {
            "model_path": config.model_path,
            "split": config.split,
            "num_seeds": config.num_seeds,
            "graded_levels": config.graded_levels,
            "num_epochs": config.num_epochs,
            "forget_size": len(forget_data),
            "retain_size": len(retain_data),
        },
        "graded_retraining": {},
        "dualoptim_unlearning": {},
        "mia_results": {},
        "miau_scores": {},
        "summary": {}
    }
    
    start_time = time.time()
    
    # ===== PHASE 1: Graded Retraining =====
    print("\n" + "=" * 70)
    print("PHASE 1: GRADED RETRAINING")
    print("=" * 70)
    
    graded_models = {}  # {level: {seed: model}}
    graded_losses = {}  # {level: {seed: {"forget": [...], "retain": [...]}}}
    
    for level in config.graded_levels:
        level_key = f"retrain_{int(level*100)}"
        graded_models[level_key] = {}
        graded_losses[level_key] = {}
        
        print(f"\n--- Retraining Level: {int(level*100)}% ---")
        
        for seed in range(config.num_seeds):
            print(f"\nSeed {seed}:")
            
            # Create retrained model
            model = create_graded_retrain_model(
                config.model_path, forget_data, retain_data, level,
                tokenizer, config, seed, config.device
            )
            
            # Compute losses
            print("  Computing losses...")
            forget_losses = compute_per_sample_losses(model, forget_data, tokenizer, config.device)
            retain_losses = compute_per_sample_losses(model, retain_data, tokenizer, config.device)
            
            graded_losses[level_key][seed] = {
                "forget": forget_losses.tolist(),
                "retain": retain_losses.tolist(),
                "forget_mean": float(np.nanmean(forget_losses)),
                "retain_mean": float(np.nanmean(retain_losses)),
            }
            
            print(f"  Forget loss: {np.nanmean(forget_losses):.4f}")
            print(f"  Retain loss: {np.nanmean(retain_losses):.4f}")
            
            # Free memory
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    all_results["graded_retraining"] = graded_losses
    
    # ===== PHASE 2: DualOptim+ Unlearning =====
    print("\n" + "=" * 70)
    print("PHASE 2: DUALOPTIM+ UNLEARNING")
    print("=" * 70)
    
    dualoptim_losses = {}
    
    for seed in range(config.num_seeds):
        print(f"\nSeed {seed}:")
        
        # Load base model
        config_hf = AutoConfig.from_pretrained(config.model_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            config=config_hf,
            torch_dtype=torch.float32,
        ).to(config.device)
        
        # Run DualOptim+ unlearning
        unlearned_model = run_dualoptim_unlearning(
            base_model, forget_data, retain_data, tokenizer, config, seed, config.device
        )
        
        # Compute losses
        print("  Computing losses...")
        forget_losses = compute_per_sample_losses(unlearned_model, forget_data, tokenizer, config.device)
        retain_losses = compute_per_sample_losses(unlearned_model, retain_data, tokenizer, config.device)
        
        dualoptim_losses[seed] = {
            "forget": forget_losses.tolist(),
            "retain": retain_losses.tolist(),
            "forget_mean": float(np.nanmean(forget_losses)),
            "retain_mean": float(np.nanmean(retain_losses)),
        }
        
        print(f"  Forget loss: {np.nanmean(forget_losses):.4f}")
        print(f"  Retain loss: {np.nanmean(retain_losses):.4f}")
        
        # Free memory
        del base_model, unlearned_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    all_results["dualoptim_unlearning"] = dualoptim_losses
    
    # ===== PHASE 3: MIA Computation =====
    print("\n" + "=" * 70)
    print("PHASE 3: MIA COMPUTATION")
    print("=" * 70)
    
    mia_results = {"graded": {}, "dualoptim": {}}
    
    # MIA for graded retraining
    for level_key in graded_losses:
        mia_results["graded"][level_key] = []
        
        for seed in range(config.num_seeds):
            forget_losses = np.array(graded_losses[level_key][seed]["forget"])
            retain_losses = np.array(graded_losses[level_key][seed]["retain"])
            
            mia = compute_mia_accuracy(forget_losses, retain_losses, seed)
            mia_results["graded"][level_key].append(mia)
    
    # MIA for DualOptim+
    mia_results["dualoptim"] = []
    for seed in range(config.num_seeds):
        forget_losses = np.array(dualoptim_losses[seed]["forget"])
        retain_losses = np.array(dualoptim_losses[seed]["retain"])
        
        mia = compute_mia_accuracy(forget_losses, retain_losses, seed)
        mia_results["dualoptim"].append(mia)
    
    all_results["mia_results"] = mia_results
    
    # ===== PHASE 4: MIAU Scores =====
    print("\n" + "=" * 70)
    print("PHASE 4: MIAU SCORE COMPUTATION")
    print("=" * 70)
    
    # Get baseline (retrain_0) and retrained (retrain_100) MIA for reference
    baseline_mias = [m["accuracy"] for m in mia_results["graded"]["retrain_0"]]
    retrain_mias = [m["accuracy"] for m in mia_results["graded"]["retrain_100"]]
    
    baseline_mia_mean = np.mean(baseline_mias)
    retrain_mia_mean = np.mean(retrain_mias)
    
    print(f"Baseline MIA (0%): {baseline_mia_mean:.4f}")
    print(f"Retrained MIA (100%): {retrain_mia_mean:.4f}")
    
    # MIAU for graded retraining (monotonicity test)
    miau_graded = {}
    for level_key in graded_losses:
        level_mias = [m["accuracy"] for m in mia_results["graded"][level_key]]
        level_mia_mean = np.mean(level_mias)
        
        miau_scores = []
        for seed in range(config.num_seeds):
            miau = compute_miau_score(baseline_mias[seed], retrain_mias[seed], level_mias[seed], config.alpha)
            miau_scores.append(miau)
        
        miau_graded[level_key] = {
            "mia_mean": level_mia_mean,
            "mia_std": np.std(level_mias),
            "miau_mean": np.mean(miau_scores),
            "miau_std": np.std(miau_scores),
            "per_seed": miau_scores
        }
        
        print(f"{level_key}: MIA={level_mia_mean:.4f}, MIAU={np.mean(miau_scores):.2f}")
    
    # MIAU for DualOptim+
    dualoptim_mias = [m["accuracy"] for m in mia_results["dualoptim"]]
    dualoptim_mia_mean = np.mean(dualoptim_mias)
    
    dualoptim_miau_scores = []
    for seed in range(config.num_seeds):
        miau = compute_miau_score(baseline_mias[seed], retrain_mias[seed], dualoptim_mias[seed], config.alpha)
        dualoptim_miau_scores.append(miau)
    
    miau_dualoptim = {
        "mia_mean": dualoptim_mia_mean,
        "mia_std": np.std(dualoptim_mias),
        "miau_mean": np.mean(dualoptim_miau_scores),
        "miau_std": np.std(dualoptim_miau_scores),
        "per_seed": dualoptim_miau_scores
    }
    
    print(f"DualOptim+: MIA={dualoptim_mia_mean:.4f}, MIAU={np.mean(dualoptim_miau_scores):.2f}")
    
    all_results["miau_scores"] = {
        "graded": miau_graded,
        "dualoptim": miau_dualoptim
    }
    
    # ===== PHASE 5: Monotonicity Analysis =====
    print("\n" + "=" * 70)
    print("PHASE 5: MONOTONICITY ANALYSIS")
    print("=" * 70)
    
    miau_trajectory = [miau_graded[f"retrain_{int(l*100)}"]["miau_mean"] for l in config.graded_levels]
    
    # Check monotonicity
    violations = []
    for i in range(len(miau_trajectory) - 1):
        if miau_trajectory[i] > miau_trajectory[i + 1]:
            violations.append((config.graded_levels[i], config.graded_levels[i + 1]))
    
    monotonic = len(violations) == 0
    
    print(f"MIAU trajectory: {[f'{m:.2f}' for m in miau_trajectory]}")
    print(f"Monotonic: {'YES' if monotonic else 'NO'}")
    if violations:
        print(f"Violations: {violations}")
    
    all_results["summary"] = {
        "monotonic": monotonic,
        "violations": [(f"{int(v[0]*100)}%", f"{int(v[1]*100)}%") for v in violations],
        "miau_trajectory": miau_trajectory,
        "baseline_mia": baseline_mia_mean,
        "retrain_mia": retrain_mia_mean,
        "dualoptim_mia": dualoptim_mia_mean,
        "dualoptim_miau": np.mean(dualoptim_miau_scores),
        "total_time_seconds": time.time() - start_time
    }
    
    # ===== Save Results =====
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(config.output_dir, f"full_results_{timestamp}.json")
    
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"Total time: {(time.time() - start_time)/60:.1f} minutes")
    print(f"Results saved to: {output_file}")
    
    # Print summary table
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Level':<15} {'MIA (FvR)':<15} {'MIAU':<15}")
    print("-" * 45)
    for level in config.graded_levels:
        level_key = f"retrain_{int(level*100)}"
        mia = miau_graded[level_key]["mia_mean"]
        miau = miau_graded[level_key]["miau_mean"]
        print(f"{level_key:<15} {mia:.4f}          {miau:.2f}")
    print("-" * 45)
    print(f"{'DualOptim+':<15} {dualoptim_mia_mean:.4f}          {np.mean(dualoptim_miau_scores):.2f}")
    
    return all_results


def main():
    config = ExperimentConfig()
    results = run_full_experiment(config)
    return results


if __name__ == "__main__":
    main()
