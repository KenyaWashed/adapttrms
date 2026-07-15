<p align="center">
  <strong>TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN</strong><br>
  <strong>KHOA CÔNG NGHỆ THÔNG TIN</strong>
</p>

<p align="center">
  <img src="./report/images/logo-khtn.png" width="120">
</p>

# Xây dựng mô hình học sâu trong lĩnh vực tài chính thông qua các mô hình ngôn ngữ lớn

**Chương trình chính quy — Khóa luận tốt nghiệp**

| | Thông tin |
|---|---|
| **Sinh viên thực hiện** | Trần Duy Khang — 22120153 |
| | Trần Mạnh Hùng — 22120117 |
| **Giáo viên hướng dẫn** | TS. Nguyễn Tiến Huy |
| | ThS. Nguyễn Trần Duy Minh |
| **Thời gian** | Tp. Hồ Chí Minh, tháng 07/2026 |

---

## Giới thiệu

Repo này chứa mã nguồn, dữ liệu mẫu và các notebook thực nghiệm cho khóa luận tốt nghiệp **"Xây dựng mô hình học sâu trong lĩnh vực tài chính thông qua các mô hình ngôn ngữ lớn"**.

Dự án dựa trên nghiên cứu [Adapting Large Language Models via Reading Comprehension](https://huggingface.co/papers/2309.09530) (ICLR 2024), áp dụng phương pháp **continued pre-training trên domain-specific corpora** kết hợp với kiến trúc **TinyRecursiveModel (TRM)** tự phát triển để đánh giá trên các bài toán tài chính.

### Ý tưởng chính

- **Chuyển đổi dữ liệu thô → Reading Comprehension**: Biến đổi văn bản pre-training thành dạng đọc hiểu, giúp LLM học domain knowledge mà vẫn giữ khả năng prompting.
- **TinyRecursiveModel (TRM)**: Mô hình nhỏ gọn (~140M params) sử dụng cơ chế recursive reasoning, deep supervision, Mixture-of-Adapters, và RoPE.
- **Đánh giá trên Finance benchmarks**: NER, FPB, FiQA_SA, Headline, ConvFinQA từ dataset [AdaptLLM/finance-tasks](https://huggingface.co/datasets/AdaptLLM/finance-tasks).

<p align='center'>
    <img src="./images/comparison.png" width="700">
</p>

---

## Cấu trúc dự án

```
adapttrms/
├── configs/                        # File cấu hình YAML
│   ├── train.yaml                  #   Cấu hình huấn luyện TRM
│   └── inference.yaml              #   Cấu hình suy luận
├── data_samples/                   # Dữ liệu mẫu + SentencePiece models
│   ├── input-raw-texts/            #   Văn bản thô đầu vào
│   ├── domain.spm / general.spm    #   Mô hình SentencePiece
│   └── README.md
├── scripts/                        # Shell scripts
│   ├── train.sh                    #   Huấn luyện
│   ├── inference.sh                #   Suy luận & đánh giá
│   └── README.md
├── src/                            # Mã nguồn chính
│   ├── models/
│   │   ├── model.py                #   Factory functions tải mô hình
│   │   └── tiny_recursive_model.py #   TinyRecursiveModel (TRM)
│   ├── dataset_readers/
│   │   ├── task.py                 #   Định nghĩa các task benchmark
│   │   ├── train_dsr.py            #   Dataset reader (huấn luyện)
│   │   └── inference_dsr.py        #   Dataset reader (suy luận)
│   ├── data/collators.py           #   Data collator
│   └── utils/                      #   Metric, cache, QA utils
├── train.py                        # Entry point huấn luyện (Hydra)
├── inference.py                    # Entry point suy luận (Hydra)
├── raw2read.py                     # Chuyển đổi raw → reading comprehension
├── adapttrm-runner.ipynb           # ★ Notebook chính (Kaggle inference)
├── requirements.txt                # Thư viện phụ thuộc
├── HuongDanCaiDat.txt              # Hướng dẫn cài đặt (tiếng Việt)
├── HuongDanSuDung.txt              # Hướng dẫn sử dụng (tiếng Việt)
└── report/                         # Báo cáo khóa luận (LaTeX)
```

---

## Cài đặt

### Yêu cầu
- Python ≥ 3.8 (khuyến nghị 3.10+)
- PyTorch ≥ 2.0 với CUDA (khuyến nghị CUDA 11.8+)
- GPU NVIDIA ≥ 8GB VRAM

### Các bước cài đặt

```bash
# 1. Clone repo
git clone https://github.com/KenyaWashed/adapttrms.git
cd adapttrms

# 2. Tạo môi trường ảo
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Cài PyTorch (ví dụ CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 4. Cài các thư viện phụ thuộc
pip install -r requirements.txt
```

> 📖 Xem chi tiết tại [HuongDanCaiDat.txt](./HuongDanCaiDat.txt)

---

## Sử dụng

### 1. Chuyển đổi dữ liệu thô → Reading Comprehension

```bash
python raw2read.py
```

### 2. Huấn luyện TinyRecursiveModel

```bash
# Huấn luyện trên tất cả task finance
python train.py

# Hoặc tùy chỉnh
python train.py task_name=NER num_epochs=10 batch_size=4 dim=384
```

### 3. Inference & Evaluate

#### ★ Cách chính: Dùng notebook trên Kaggle

Mở file **[adapttrm-runner.ipynb](./adapttrm-runner.ipynb)** trên Kaggle, chạy các cell theo thứ tự:

1. Clone repo & cài đặt thư viện
2. Cấu hình cache HuggingFace
3. Chạy `raw2read.py` (tùy chọn)
4. Chạy inference trên toàn bộ finance tasks

```bash
# Cell chính trong notebook:
DOMAIN='finance'
MODEL_NAME='tiny_recursive'
MODEL_TYPE='custom'
N_GPU=2

bash scripts/inference.sh $DOMAIN $MODEL_NAME False True $N_GPU $MODEL_TYPE \
  vocab_size=50000 output_dir=/tmp/output res_dir=/tmp/res cache_dir=/tmp/cache
```

#### Cách thay thế: Chạy trực tiếp

```bash
# Mô hình custom TRM (với checkpoint)
python inference.py \
    model_name=tiny_recursive model_type=custom \
    task_name=NER+FPB+FiQA_SA+Headline+ConvFinQA \
    add_bos_token=False model_parallel=False \
    checkpoint_path=./checkpoints/v7_all_tasks/best_ep5_step400.pt

# Mô hình HuggingFace
python inference.py \
    model_name=AdaptLLM/finance-LLM \
    task_name=NER+FPB+FiQA_SA+Headline+ConvFinQA \
    add_bos_token=False model_parallel=False
```

> 📖 Xem chi tiết tại [HuongDanSuDung.txt](./HuongDanSuDung.txt)

---

## Finance Benchmark Tasks

| Task | Loại | Metric | Dataset |
|------|------|--------|---------|
| **NER** | Text completion | Entity-level F1 | AdaptLLM/finance-tasks |
| **FPB** | 3-class classification | Weighted F1 | AdaptLLM/finance-tasks |
| **FiQA_SA** | 3-class classification | Weighted F1 | AdaptLLM/finance-tasks |
| **Headline** | 2-class classification | AvgF1 | AdaptLLM/finance-tasks |
| **ConvFinQA** | Text completion | Exact Match | AdaptLLM/finance-tasks |

---

## Kiến trúc TinyRecursiveModel (TRM)

| Tham số | Giá trị |
|---------|---------|
| Hidden dim | 384 |
| Attention heads | 6 |
| Transformer layers | 3 (×2 effective) |
| Latent recursions | 3 |
| Improvement cycles | 3 |
| Vocab size | 50,000 (GPT-2 tokenizer) |
| Tổng params | ~140M |

**Đặc điểm chính:**
- Recursive reasoning với latent state `z` và prediction state `y`
- Deep supervision qua nhiều improvement cycles
- Mixture-of-Adapters cho task routing
- RoPE (Rotary Position Embedding)
- DeepNorm + LayerDrop cho training ổn định
- Gradient checkpointing tiết kiệm ~30% VRAM

---

## Tài liệu tham khảo

- **Paper gốc:** [Adapting Large Language Models via Reading Comprehension](https://huggingface.co/papers/2309.09530) — ICLR 2024
- **Code gốc (Microsoft):** [LMOps/adaptllm](https://github.com/microsoft/LMOps/tree/main/adaptllm)
- **Mô hình HuggingFace:** [AdaptLLM](https://huggingface.co/AdaptLLM) · [Instruction-Pretrain](https://huggingface.co/instruction-pretrain)

### Citation

```bibtex
@inproceedings{
cheng2024adapting,
title={Adapting Large Language Models via Reading Comprehension},
author={Daixuan Cheng and Shaohan Huang and Furu Wei},
booktitle={The Twelfth International Conference on Learning Representations},
year={2024},
url={https://openreview.net/forum?id=y886UXPEZ0}
}
```

---

<p align="center">
  <sub>Khóa luận tốt nghiệp — Khoa CNTT, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM — 07/2026</sub>
</p>