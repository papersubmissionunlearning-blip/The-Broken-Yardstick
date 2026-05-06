# 1. Download Datasets

### 1.1 Downloading the MUCAC Dataset

To download the MUCAC dataset, run the following script:

```bash
python download_mucac.py
```

Ensure that the dataset is organized in the following directory structure:

```
data/MUCAC
├── CelebAMask-HQ
│   ├── CelebA-HQ-img
│   ├── CelebAMask-HQ-mask-anno
│   ├── CelebA-HQ-to-CelebA-mapping.txt
│   ├── CelebAMask-HQ-attribute-anno.txt
│   ├── CelebAMask-HQ-pose-anno.txt
├── CelebA-HQ-attribute.txt
├── CelebA-HQ-identity.txt
```

```python
!python download_mucac.py
```

### 1.2 Downloading the Remaining Datasets

The remaining datasets are going to be downloaded by library call automatically, so there is no need to perform additional steps.

# 2. Train the Base Model

First, the base models need to be trained.

---

### Allowed Values

**`-net` (Model Architectures):**
- `ResNet18`
- `AllCNN`
- `ViT`

**`-dataset` (Datasets and Class Counts):**
- `Cifar10` — 10 classes
- `Cifar20` — 20 classes
- `Mnist` — 10 classes
- `MUCAC` — 2 classes

```python
!python train_model.py -net "ResNet18" -dataset "Cifar10" -classes 10
```

## 3. Perform Data Splits

To generate the data splits, call the `generate_and_save_balanced_split` function from `generate_splits.py`.

Make sure to invoke this function **immediately after loading the train set** in either `main.py` or `train_model.py`.

### Required Parameters

| Parameter           | Example Value         | Notes                                                                 |
|---------------------|-----------------------|-----------------------------------------------------------------------|
| `dataset_name`      | `"Cifar10"`           | Allowed values: `"Cifar10"`, `"Cifar20"`, `"Mnist"`, `"MUCAC"`        |
| `num_classes`       | `10`                  | Cifar10/Mnist → 10, Cifar20 → 20, MUCAC → 2                           |
| `forget_per_class`  | `500`                 | Cifar10: 500, Cifar20: 50, Mnist: 600, MUCAC: 527                     |
| `seeds`             | `list(range(1, 11))`  | Use 10 different seeds for robustness                                |
| `output_csv_path`   | `"splits/split_indices_Cifar10.csv"` | Change accordingly to dataset name (e.g., `split_indices_Mnist.csv`) |

**Note**: Since the splits are already generated and included in the `source` folder, you may **omit this step (3)**.

## 4. Start Unlearning

### 4.1 Change Weight Path

Update the `default_weight_path` in `main.py` using the correct path based on your **model** and **dataset**.

| Dataset   | Model     | Filename                              |
|-----------|-----------|----------------------------------------|
| `Cifar10` | `ResNet18`| `ResNet18-Cifar10-20-best.pth`         |
| `Cifar10` | `AllCNN`  | `AllCNN-Cifar10-20-best.pth`           |
| `Cifar10` | `ViT`     | `ViT-Cifar10-7-best.pth`              |
| `Cifar20` | `ResNet18`| `ResNet18-Cifar20-38-best.pth`         |
| `Cifar20` | `AllCNN`  | `AllCNN-Cifar20-40-best.pth`           |
| `MNIST`   | `ResNet18`| `ResNet18-MNIST-4-best.pth`           |
| `MNIST`   | `AllCNN`  | `AllCNN-MNIST-4-best.pth`             |
| `MUCAC`   | `ResNet18`| `ResNet18-MUCAC-30-best.pth`           |

Pass the corrected values into:

```python
default_weight_path = os.path.join(current_dir, "checkpoint", "<ModelName>", "<Filename>.pth")
```

### 4.2 Change Parameters for Dataset Split Configuration

Update the following values in `main.py` when calling:

#### `load_forget_retain_indices(...)`
- `dataset_name = "Cifar10"` → set to: `"Cifar20"` / `"Mnist"` / `"MUCAC"`
- `forget_per_class = 500` → set to:
  - `50` for Cifar20
  - `600` for Mnist
  - `527` for MUCAC
- `csv_path = "splits/split_indices_Cifar10.csv"` → set to:
  - `"splits/split_indices_Cifar20.csv"`
  - `"splits/split_indices_Mnist.csv"`
  - `"splits/split_indices_MUCAC.csv"`
- `num_classes = 10` → set to:
  - `20` for Cifar20
  - `10` for Mnist
  - `2` for MUCAC

#### `transfer_percent_from_forget_to_retain(...)`
- `dataset_name = "Cifar10"` → set accordingly as above
- `num_classes = 10` → change to match the dataset

### 4.3 Run the Experiments

Change the arguments accordingly.

### Allowed Values

**`-net` (Model Architectures):**
- `ResNet18`
- `AllCNN`
- `ViT`

**`-dataset` (Datasets and Class Counts):**
- `Cifar10` — 10 classes
- `Cifar20` — 20 classes
- `Mnist` — 10 classes
- `MUCAC` — 2 classes

```python
methods = ["baseline",
           "finetune",
            "teacher",
            "amnesiac",
           "ssdtuning",
           "retrain"]

for method in methods:
    for i in range(1, 11):
        output_file = f"Results_<datasetname>_<modelname>/{method}_<datasetname>_<modelname>_seed_{i}.txt" #change <datasetname> and <modelname> accordingly
        !python main.py  -net "ResNet18" -dataset "Cifar10" -classes 10 -seed {i} -method {method}  > {output_file}
```

### 4.4 Run the Gradual Unlearning

The `-ret_perc` parameter controls the percentage of the **forget set** that is transferred to the **retain set**.

| Retrain Setting | `-ret_perc` Value | Description                                    |
|-----------------|-------------------|------------------------------------------------|
| `Retrain25`     | `75`              | Transfer 75% of forget set into retain set     |
| `Retrain50`     | `50`              | Transfer 50% of forget set into retain set     |
| `Retrain75`     | `25`              | Transfer 25% of forget set into retain set     |

Refer to the paper for details on how these retraining configurations are used in evaluation.

```python
for i in range(1, 11):
  output_file = f"Results_<datasetname>_<modelname>/retrain75_mucac_resnet_seed_{i}.txt"
  !python main.py -seed {i} -net "ResNet18" -dataset "Cifar10" -classes 10 -method "retrain" -ret_perc 75 > {output_file}
```

## 5. Perform Results Analysis

To begin analyzing the results from unlearning experiments, follow these steps:

### Step 1: Convert Raw Logs to CSV

For each folder generated during unlearning runs, execute the script below. Update the `folder_path` variable in the script to match the folder you want to process.

```python
!python convert_csv.py
```

### Step 2: Calculate MIAU Scores per Seed

Next, compute $f_i$, $MUS_i$, and $MIAU$ scores across different seeds using the script below.
Make sure to update `csv_path` variable to the correct converted CSV file and `final_df.to_csv(...)` to the desired output file name.

```python
!python calculate_miau_per_seed.py
```

### Step 3: Perform Visualizations

Use the following scripts to generate plots and tables for analyzing unlearning results.

- **`box_plots_baseline_retrain.py`**
  - Generates box plots comparing MIA score distributions (Forget vs Retain, Forget vs Test, Retain vs Test) before and after unlearning.
  - Make sure to update the `files` dictionary and `plt.savefig()` path.

```python
!python box_plots_baseline_retrain.py
```

- **`bargraph_retrains.py`**
  - Plots average MIAU scores across 10 random seeds for 25%, 50%, and 75% retraining levels.
  - Update the `files` dictionary and `plt.savefig()` path.

```python
!python bargraph_retrains.py
```

- **`p_value_heatmap.py`**
  - Creates a heatmap of one-sided p-values from paired t-tests comparing MIAU scores between retraining levels.
  - Update the `files` dictionary and `plt.savefig()` path.

```python
!python p_value_heatmap.py
```

- **`latex_tables_generation.py`**
  - Generates LaTeX-formatted tables summarizing accuracy, MIAU scores, and other metrics.
  - Change the `files` dictionary and `with open(...)` output file path.

```python
!python latex_tables_generation.py
```
