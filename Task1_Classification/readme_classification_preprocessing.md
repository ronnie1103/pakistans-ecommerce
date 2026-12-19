# Classification 数据预处理及使用说明

分类部分的数据预处理已经完成。LDA 和 Logistic Regression 将使用相同的基础预处理数据进行模型训练和测试，以保证后续模型比较的公平性。

---

## 1. 分类目标（Classification Objective）

预测一个商品项最终会被完成还是取消。

原始数据中存在多种订单状态，本次分类研究只保留 `status` 为 `complete` 和 `canceled` 的记录，其他状态暂不纳入研究范围。

- 0：Completed（完成）
- 1：Canceled（取消）

筛选后的数据分布如下：

| 类别 | 数量 | 占比 |
|---|---:|---:|
| Completed | 233,685 | 53.73% |
| Canceled | 201,249 | 46.27% |
| Total | 434,934 | 100% |

由于两个类别的分布比较均衡，因此没有进行过采样、欠采样或 SMOTE 等操作。

---

## 2. 特征选择（Feature Selection）

通过 EDA、描述性统计、数值特征分析、类别特征分析和时间特征分析，最终选择了以下 8 个特征作为基础模型的输入。

| Feature | 含义 | 类型 |
|---|---|---|
| price | 商品价格 | Numerical |
| qty_ordered | 购买数量 | Numerical |
| discount_amount | 折扣金额 | Numerical |
| category_name_1 | 商品类别 | Categorical |
| payment_method | 支付方式 | Categorical |
| order_year | 下单年份 | Categorical |
| order_month | 下单月份 | Categorical |
| order_weekday | 下单星期 | Categorical |

其中，年份、月份和星期是通过 `created_at` 提取的时间特征。

没有使用 `BI Status` 等可能造成数据泄漏的特征，也没有直接使用商品编号、订单编号和客户编号等标识型特征。

此外，考虑到 `sales_commission_code` 的缺失率较高，以及 `grand_total` 等特征在预测时点的可用性尚未确认，因此没有将它们纳入基础模型。

---

## 3. 数据预处理（Data Preprocessing）

### 3.1 数据划分（Train-Test Split）

使用 `GroupShuffleSplit`，按照订单编号 `increment_id` 进行约 80% 训练集和 20% 测试集的划分，并设置 `random_state=42`。

由于一个订单可能包含多个商品项，因此按照订单编号进行分组划分，避免同一个订单中的商品项同时出现在训练集和测试集中。

| Dataset | 商品项数量 | 独立订单数量 |
|---|---:|---:|
| Training Set | 347,439 | 254,526 |
| Testing Set | 87,495 | 63,632 |
| Total | 434,934 | 318,158 |

划分后的类别分布：

| Class | Original | Training | Testing |
|---|---:|---:|---:|
| Completed | 53.73% | 53.72% | 53.77% |
| Canceled | 46.27% | 46.28% | 46.23% |

两个数据集不存在重叠订单，类别分布也基本保持一致。

### 3.2 缺失值处理（Missing Value Handling）

将 `category_name_1` 中的缺失值填充为 `Unknown`，作为一个独立的商品类别。

| Dataset | 处理前缺失值 | 处理后缺失值 |
|---|---:|---:|
| Training Set | 5,214 | 0 |
| Testing Set | 1,287 | 0 |

其他选定特征不存在缺失值，因此不需要进行额外的缺失值处理。

### 3.3 独热编码（One-Hot Encoding）

对五个类别型特征进行 One-Hot Encoding，将类别信息转换为数值型的 0/1 特征。

使用 `drop="first"` 删除每组类别中的一个冗余编码列，以减少完全多重共线性问题。

| Feature | 编码前列数 | 编码后列数 |
|---|---:|---:|
| category_name_1 | 1 | 15 |
| payment_method | 1 | 17 |
| order_year | 1 | 2 |
| order_month | 1 | 11 |
| order_weekday | 1 | 6 |
| Total | 5 | 51 |

加上原本的三个数值型特征，最终共有 54 个输入特征。

编码器只在训练集上进行拟合，测试集使用相同的编码规则。

### 3.4 标准化（Standardization）

使用 `StandardScaler` 对以下三个数值型特征进行标准化：

- price
- qty_ordered
- discount_amount

One-Hot Encoding 产生的 0/1 特征保持不变。

标准化器只使用训练集计算均值和标准差，测试集使用训练集的参数进行转换，避免数据泄漏。

标准化后的统计结果：

| Feature | Training Mean | Training Std | Testing Mean | Testing Std |
|---|---:|---:|---:|---:|
| price | 0.0000 | 1.0000 | -0.0045 | 0.9949 |
| qty_ordered | 0.0000 | 1.0000 | 0.0150 | 2.3429 |
| discount_amount | 0.0000 | 1.0000 | -0.0086 | 0.9661 |

测试集使用训练集的标准化参数，因此其均值和标准差不一定等于 0 和 1。

其中，`qty_ordered` 的测试集标准差较大，具体原因和可能的优化方法见第 5 部分。

### 3.5 异常值处理（Outlier Handling）

在 EDA 过程中发现部分数值型特征存在右偏分布和极端值。

目前没有删除或修改这些极端值，因为没有足够证据证明它们属于错误数据。

为了保留原始信息，基础模型暂时使用未进行额外异常值处理的数据。

### 3.6 最终检查（Final Validation）

预处理完成后，进行了以下检查：

| 检查项目 | 结果 |
|---|---|
| Training Missing Values | 0 |
| Testing Missing Values | 0 |
| Training Infinite Values | 0 |
| Testing Infinite Values | 0 |
| Same Feature Columns | True |
| Training Index Alignment | True |
| Testing Index Alignment | True |
| Overlapping Orders | 0 |
| Training Target Classes | 0, 1 |
| Testing Target Classes | 0, 1 |

所有检查均已通过。

最终数据维度：

| Dataset | Shape |
|---|---|
| X_train | (347439, 54) |
| X_test | (87495, 54) |
| y_train | (347439,) |
| y_test | (87495,) |

---

## 4. 文件使用说明（File Usage）

### 4.1 GitHub 文件结构

由于部分 CSV 文件较大，因此分类预处理结果以 ZIP 压缩包的形式上传至 GitHub。

下载 GitHub 仓库后，首先解压：

`classification_preprocessing_output.zip`

确保解压后的文件夹名称为：

`classification_preprocessing_output`

建议保持以下项目结构：

```text
Project/
├── 01_General_Preprocessing.ipynb
├── cleaned_data.zip
├── classification_preprocessing.ipynb
├── classification_preprocessing_output.zip
├── readme_classification_preprocessing.md
├── LDA.ipynb
├── Logistic_Regression.ipynb
│
└── classification_preprocessing_output/
    ├── groups_train.csv
    ├── X_test.csv
    ├── X_test_raw.csv
    ├── X_train.csv
    ├── X_train_raw.csv
    ├── y_test.csv
    └── y_train.csv
```

其中，LDA.ipynb 和 Logistic_Regression.ipynb 为后续模型训练文件。

模型训练的 Notebook 应放在项目根目录下，并从项目根目录运行。

注意：解压时不要产生重复嵌套的文件夹，确保 CSV 文件直接位于 `classification_preprocessing_output` 文件夹内。

### 4.2 文件用途

| 文件 | 内容 |
|---|---|
| 01_General_Preprocessing.ipynb | 公共数据清洗代码 |
| cleaned_data.zip | 公共清洗后的数据集压缩包 |
| classification_preprocessing.ipynb | 完整的分类数据预处理代码 |
| classification_preprocessing_output.zip | 分类预处理结果压缩包 |
| readme_classification_preprocessing.md | 数据预处理及使用说明 |

分类预处理结果压缩包包含以下七个 CSV 文件：

| 文件 | 内容 |
|---|---|
| X_train.csv | 预处理后的训练集特征 |
| X_test.csv | 预处理后的测试集特征 |
| y_train.csv | 训练集目标标签 |
| y_test.csv | 测试集目标标签 |
| X_train_raw.csv | 编码和标准化前的训练集特征 |
| X_test_raw.csv | 编码和标准化前的测试集特征 |
| groups_train.csv | 训练集对应的订单编号 |

### 4.3 基础模型的数据读取方式（Baseline Model）

解压 `classification_preprocessing_output.zip` 后，从项目根目录运行模型训练 Notebook。

使用以下代码读取数据：

```python
import pandas as pd
from pathlib import Path

# Define relative data path
data_path = Path("classification_preprocessing_output")

# Load training and testing features
X_train = pd.read_csv(data_path / "X_train.csv")
X_test = pd.read_csv(data_path / "X_test.csv")

# Load target labels
y_train = pd.read_csv(
    data_path / "y_train.csv"
).squeeze("columns")

y_test = pd.read_csv(
    data_path / "y_test.csv"
).squeeze("columns")

# Check dataset shape
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
```

预期输出：

```text
X_train: (347439, 54)
X_test: (87495, 54)
y_train: (347439,)
y_test: (87495,)
```

这四个文件已经完成全部基础预处理，可以直接用于 LDA 和 Logistic Regression 的模型训练和测试。

- `X_train`：用于模型训练的输入特征。
- `y_train`：用于模型训练的真实标签。
- `X_test`：用于模型预测的输入特征。
- `y_test`：用于比较预测结果与真实标签。

不需要重新进行数据划分、One-Hot Encoding 或 Standardization。

这里使用的是相对路径（Relative Path），因此不依赖个人电脑上的具体文件存放位置。

如果实际文件夹名称或存放位置不同，只需要修改 `data_path`，不需要修改后续的数据读取代码。

### 4.4 模型优化的数据读取方式（Model Enhancement）

如果需要修改预处理方法或进行分组交叉验证，可以额外读取以下文件：

```python
X_train_raw = pd.read_csv(
    data_path / "X_train_raw.csv"
)

X_test_raw = pd.read_csv(
    data_path / "X_test_raw.csv"
)

groups_train = pd.read_csv(
    data_path / "groups_train.csv"
).squeeze("columns")

print("X_train_raw:", X_train_raw.shape)
print("X_test_raw:", X_test_raw.shape)
print("groups_train:", groups_train.shape)
```

预期输出：

```text
X_train_raw: (347439, 8)
X_test_raw: (87495, 8)
groups_train: (347439,)
```

各文件的具体用途：

- `X_train_raw`：用于尝试不同的预处理方法，例如对数转换、特征选择等。
- `X_test_raw`：用于在确定最终优化方案后，对测试数据应用相同的预处理方法。
- `groups_train`：用于按照订单编号进行分组交叉验证。
- `y_train` 和 `y_test`：继续使用原有的目标标签。

原始特征文件尚未进行缺失值填充、One-Hot Encoding 和 Standardization，因此如果使用原始特征重新训练模型，需要重新执行相应的预处理操作。

如果进行交叉验证，可以使用 `GroupKFold` 或 `StratifiedGroupKFold`，避免同一个订单中的商品项同时出现在训练折和验证折中。

每个训练折应独立拟合编码器和标准化器，避免数据泄漏。

### 4.5 重新运行完整预处理

如果需要查看或重新运行完整的数据预处理流程，可以使用：

- `classification_preprocessing.ipynb`
- `cleaned_data.zip`

首先将 `cleaned_data.zip` 解压，获得 `cleaned_data.csv`，并将其放在项目根目录下。

然后运行 `classification_preprocessing.ipynb`。

如果重新运行 Notebook 中的数据导出部分，需要确保导出的七个 CSV 文件最终保存在 `classification_preprocessing_output` 文件夹中。

正常进行基础模型训练时，不需要重新运行预处理 Notebook。

---

## 5. 可考虑的模型优化方向（Model Enhancement）

### 5.1 qty_ordered 存在的问题

在 EDA 和标准化过程中发现，`qty_ordered`（购买数量）存在明显的右偏分布和极端值。

大部分商品的购买数量为 1，但少数记录的购买数量达到 1000。

具体统计结果如下：

| Statistic | Training Set | Testing Set |
|---|---:|---:|
| Mean | 1.2729 | 1.3177 |
| Standard Deviation | 2.9801 | 6.9821 |
| Minimum | 1 | 1 |
| Q1 | 1 | 1 |
| Median | 1 | 1 |
| Q3 | 1 | 1 |
| Maximum | 1000 | 1000 |
| 购买数量为1000的记录数 | 2 | 4 |

标准化后的训练集标准差为 1，而测试集标准差为 2.3429。

进一步检查发现，测试集中购买数量为 1000 的记录占比明显高于训练集。这些极端值对数据的分布和标准差产生了较大的影响。

目前基础预处理保留了这些记录，因为它们可能是真实的批量采购记录，而不一定是错误数据。

如果需要对 Logistic Regression 或 LDA 进行优化，可以考虑以下方向。

### 5.2 方法一：Log Transformation（对数转换）

使用 `np.log1p()` 对原始的 `qty_ordered` 进行对数转换，再进行标准化，以减小极端值的影响。

例如：

| Original Quantity | After Log Transformation |
|---:|---:|
| 1 | 0.6931 |
| 10 | 2.3979 |
| 100 | 4.6151 |
| 1000 | 6.9088 |

这是比较推荐优先尝试的方向，因为前面的 EDA 已经发现该特征存在明显的右偏分布。

需要注意：

- 必须对原始购买数量进行对数转换，而不是对已经标准化的数据进行转换。
- 可以直接使用 `X_train_raw.csv` 获取原始训练特征。
- 在训练集内部验证优化效果。
- 确定最终方案后，使用 `X_test_raw.csv` 对测试数据应用相同的转换方法。
- 标准化器仍然只能在训练数据上进行拟合。

### 5.3 方法二：Robust Scaling（稳健缩放）

尝试使用对极端值相对不敏感的缩放方法。

不过，由于 `qty_ordered` 的 Q1 和 Q3 均为 1，四分位距（IQR）为 0，因此 RobustScaler 在这个特征上的效果可能有限。

相比之下，可以优先尝试 Log Transformation。

### 5.4 方法三：Feature Selection（特征选择）

尝试移除 `qty_ordered`，通过实验比较保留和移除该特征时的模型表现，判断该特征是否对分类结果具有实际贡献。

### 5.5 其他优化方向

除了修改数据预处理方法，也可以考虑 Logistic Regression 本身的优化，例如：

- Regularization Parameter Tuning
- Classification Threshold Optimization
- Hyperparameter Tuning

以上只是提供一些可能的优化方向，并不是必须采用的方法。

建议先建立 Baseline Model，再通过训练集内部验证比较不同方法的效果。具体是否能够提升模型性能，需要根据实验结果判断。

---

## 6. 模型比较及注意事项

为了保证 LDA 和 Logistic Regression 的比较公平，建议使用统一的评价指标：

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

其中，Canceled（1）作为二分类评价中的 Positive Class。

注意事项：

1. 基础模型直接使用已经预处理完成的数据。
2. 不需要重新划分训练集和测试集。
3. 不需要重复进行 One-Hot Encoding 和 Standardization。
4. 不要单独删除或重新排列特征与标签中的记录。
5. 不要使用测试集进行参数调整或优化方案选择。
6. 如果进行交叉验证，应按照订单编号进行分组。
7. 进行交叉验证时，应在每个训练折内重新拟合预处理工具。
8. LDA 和 Logistic Regression 最终使用相同的测试样本和评价标准进行性能比较。
9. 保留基础模型的实验结果，以便比较优化前后的性能变化。
10. 使用相对路径读取数据，避免使用个人电脑的绝对路径。
11. 最终提交作业前，应将项目解压到新的文件夹中，检查所有 Notebook 是否能够正常运行。

---

## 7. 当前方案的局限性（Limitations）

- 本次分类仅针对 Completed 和 Canceled 两种状态，不代表所有订单状态的分类。
- 当前采用随机分组划分，主要评估模型在同一历史时期内的分类能力，而不是未来订单的预测能力。
- 部分数值型特征存在极端值，目前暂时保留。
- One-Hot Encoding 中使用了 `handle_unknown="ignore"` 和 `drop="first"`，因此未来出现的未知类别可能与参考类别具有相同的编码。
- 特征选择参考了完整分类数据的 EDA，因此测试集并非完全独立于探索性分析。后续优化方案应仅通过训练集内部验证确定。
- 模型假设所选特征在预测时已经可以获得，其中支付方式和折扣金额的实际记录时点仍需确认。

目前的预处理方案是两个分类模型共同使用的基础方案。后续可以根据各自模型的特点进行优化，但需要保证测试数据和评价标准的一致性。
