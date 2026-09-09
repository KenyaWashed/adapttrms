# 📝 KỊCH BẢN THUYẾT TRÌNH CHI TIẾT — KHÓA LUẬN TỐT NGHIỆP
## Đề tài: Xây dựng Mô hình Học sâu trong Lĩnh vực Tài chính thông qua các Mô hình Ngôn ngữ Lớn
### Thời lượng mục tiêu: ~60 phút (không tính Q&A)

---

## 🕐 PHÂN BỐ THỜI GIAN

| Phần | Nội dung | Thời gian |
|------|----------|-----------|
| **Chương 1** | Giới thiệu (Đặt vấn đề, Mục tiêu, Pipeline, Dữ liệu, RQ) | ~10 phút |
| **Chương 2** | Khảo sát hiện trạng (DA, Đọc hiểu, So sánh) | ~8 phút |
| **Chương 3** | Phương pháp đề xuất (Kiến trúc, Công thức, Thuật toán, Training Loop) | ~25 phút |
| **Chương 4** | Kết quả thực nghiệm (Môi trường, Bảng kết quả, Phân tích) | ~10 phút |
| **Chương 5** | Kết luận & Hướng phát triển | ~7 phút |

---

# ═══════════════════════════════════════════════
# SLIDE 1: TRANG BÌA
# ═══════════════════════════════════════════════

> **[Thời gian: ~1 phút]**

**Lời nói:**

"Kính chào Quý Thầy/Cô và các bạn. Hôm nay nhóm chúng em xin trình bày báo cáo Khóa luận Tốt nghiệp với đề tài **'Xây dựng Mô hình Học sâu trong Lĩnh vực Tài chính thông qua các Mô hình Ngôn ngữ Lớn'**.

Nhóm gồm hai thành viên: Trần Mạnh Hùng — MSSV 22120117 và Trần Duy Khang — MSSV 22120153, dưới sự hướng dẫn của Tiến sĩ Nguyễn Tiến Huy.

Bài trình bày sẽ đi qua 5 phần chính: Giới thiệu bài toán, Khảo sát hiện trạng, Phương pháp đề xuất — đây là phần trọng tâm, Kết quả thực nghiệm, và cuối cùng là Kết luận cùng hướng phát triển."

---

# SLIDE 2: MỤC LỤC

> **[Thời gian: ~30 giây]**

**Lời nói:**

"Đây là cấu trúc nội dung trình bày. Phần quan trọng nhất sẽ là Chương 3 — Phương pháp đề xuất, nơi chúng em sẽ đi sâu vào kiến trúc mô hình, các công thức toán học, thuật toán suy luận đệ quy, và vòng lặp huấn luyện. Chúng ta bắt đầu nhé."

---

# ═══════════════════════════════════════════════
# CHƯƠNG 1: GIỚI THIỆU (~10 phút)
# ═══════════════════════════════════════════════

---

# SLIDE 3: ĐẶT VẤN ĐỀ

> **[Thời gian: ~3 phút]**

**Lời nói:**

"Trước hết, chúng ta hãy xem xét tại sao việc ứng dụng các Mô hình Ngôn ngữ Lớn — hay LLMs — vào lĩnh vực tài chính lại khó khăn đến vậy.

**Thách thức thứ nhất** là **thuật ngữ và cấu trúc dữ liệu đặc thù**. Ngôn ngữ tài chính rất phức tạp — ví dụ như 'operating margin', 'EBITDA', 'price-to-earnings ratio' — đều là những khái niệm có ngữ nghĩa riêng biệt, không thể hiểu qua nghĩa đen từng từ.

**Thách thức thứ hai** là yêu cầu **suy luận số học đa bước** với độ chính xác tuyệt đối. Ví dụ: nếu bạn hỏi 'Tốc độ tăng trưởng doanh thu từ 2020 đến 2021 là bao nhiêu?', mô hình phải biết lấy (450 - 380) / 380 × 100 = 18.42%. Sai một bước là sai hoàn toàn.

**Thách thức thứ ba** là hiện tượng **'ảo giác' (hallucination)** — mô hình tự bịa ra số liệu, gây rủi ro tài chính nghiêm trọng. Hãy tưởng tượng một hệ thống tự động đưa ra quyết định đầu tư dựa trên con số 'ảo' — hậu quả có thể là hàng triệu USD.

**Thách thức thứ tư** là **chi phí huấn luyện** cực lớn. BloombergGPT — một LLM chuyên ngành tài chính — tiêu tốn hàng trăm triệu USD để huấn luyện từ đầu.

Nhìn sang cột bên phải, các phương pháp hiện tại đều có hạn chế rõ ràng:
- **Training from scratch** giống BloombergGPT thì chi phí khổng lồ.
- **DAPT** — Domain-Adaptive Pre-Training — thì bị **quên thảm khốc (catastrophic forgetting)**: mô hình mất khả năng hiểu và thực thi câu lệnh (instruction-following), không thể tương tác kiểu hỏi-đáp nữa.
- **Instruction Fine-tuning** thì phụ thuộc vào nhãn thủ công đắt đỏ.

Từ đây, **bài toán cốt lõi** được đặt ra: Làm thế nào để nâng cao **độ chính xác** và **năng lực suy luận** trong miền tài chính, đồng thời **tối thiểu hóa chi phí**?"

---

# SLIDE 4: MỤC TIÊU NGHIÊN CỨU

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Từ bài toán trên, đề tài đặt ra **ba mục tiêu nghiên cứu** cụ thể:

**Mục tiêu 1 — Kỹ nghệ dữ liệu:** Chuyển đổi văn bản tài chính thô thành dạng bài tập Đọc hiểu — Reading Comprehension. Tại sao lại là Đọc hiểu? Vì nó cho phép mô hình nạp kiến thức chuyên ngành mà vẫn giữ được khả năng prompting — khả năng hiểu và trả lời câu hỏi. Đây là ý tưởng từ công trình AdaptLLM của Cheng et al., 2024.

**Mục tiêu 2 — Kiến trúc mô hình:** Thiết kế **Tiny Recursive Model**, viết tắt là TRM — một mô hình chỉ khoảng **7 triệu tham số**, nhưng có khả năng **suy luận đệ quy**. Con số 7 triệu là cực kỳ nhỏ — để so sánh, LLaMA 7B có **7 tỷ** tham số, tức là gấp TRM **1.000 lần**. Vậy mà TRM vẫn đạt được hiệu năng cạnh tranh trên nhiều tác vụ.

**Mục tiêu 3 — Đánh giá:** Xây dựng hệ thống đánh giá đa tác vụ trên 5 benchmark tài chính chuẩn quốc tế, bao gồm cả tác vụ phân loại lẫn tác vụ sinh văn bản.

Ba mục tiêu này tương tác chặt chẽ, tạo thành một **pipeline end-to-end**: từ dữ liệu thô → huấn luyện → đánh giá."

---

# SLIDE 5: GIẢI PHÁP ĐỀ XUẤT — PIPELINE TỔNG QUAN

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Hình trên màn hình mô tả tổng quan pipeline gồm **3 giai đoạn**:

**Giai đoạn 1 — Chuyển đổi dữ liệu:** Nhận văn bản tài chính thô, dùng **Regex và Verbalizers** để tự động khai phá 6 loại tác vụ nhận thức — bao gồm Suy luận Ngôn ngữ Tự nhiên (NLI), Suy luận Nhân-quả (Common Reasoning), Phát hiện Câu Diễn giải (Paraphrase), Sinh câu từ từ vựng (Word-to-Text), Tóm tắt (Summarization), và Hoàn thành văn bản (Text Completion). Kết quả là các bộ ba {Context, Question, Answer}.

**Giai đoạn 2 — Huấn luyện Tinh chỉnh có Giám sát (SFT):** Sử dụng kiến trúc **AdaptTRM** — kết hợp Cơ chế Suy luận Đệ quy (Recursive Reasoning) và Giám sát Sâu (Deep Supervision). Đây là phần trọng tâm mà chúng em sẽ giải thích rất chi tiết ở Chương 3.

**Giai đoạn 3 — Đánh giá Đa tác vụ:** Hai cơ chế — **Choice Evaluation** cho các tác vụ trắc nghiệm (FPB, FiQA_SA, Headline) và **Completion Evaluation** cho các tác vụ sinh văn bản (NER, ConvFinQA)."

---

# SLIDE 6: MÔ TẢ DỮ LIỆU

> **[Thời gian: ~3 phút]**

**Lời nói:**

"Đề tài sử dụng bộ dữ liệu **AdaptLLM/finance-tasks** từ HuggingFace Hub — bao gồm **5 benchmark tài chính chuẩn quốc tế**. Mời quý Thầy/Cô nhìn vào bảng:

**1. NER** — Named Entity Recognition: Đây là tác vụ **sinh văn bản tự do**. Mô hình nhận một đoạn văn bản tài chính, phải sinh ra danh sách thực thể dạng 'Goldman Sachs (org), Elon Musk (person)'. Độ đo là **Entity-level F1** — phải khớp cả tên lẫn loại thực thể mới tính đúng.

**2. FPB** — Financial Phrase Bank: Phân loại cảm xúc **3 lớp** — positive, negative, neutral. Dữ liệu là các câu từ báo cáo tài chính, được gán nhãn bởi nhiều chuyên gia tài chính. Ví dụ: 'Operating profit fell to EUR 31.1 mn from EUR 37.1 mn' → nhãn **negative**. Độ đo: **Weighted F1**.

**3. FiQA_SA** — Financial Question Answering Sentiment Analysis: Cũng phân loại **3 lớp cảm xúc** (positive, negative, neutral), nhưng dữ liệu là **bình luận từ diễn đàn tài chính** — microblogs. Khó hơn FPB vì phải hiểu **ngữ cảnh hội thoại** — ví dụ 'Nvidia shares surged 200%' thì là positive mặc dù 'surged' bình thường có thể mang nghĩa tiêu cực.

**4. Headline** — Phân loại Tiêu đề Tin tức: Đây là tác vụ **phân loại nhị phân đa lớp** — mỗi tiêu đề được phân loại theo **9 tiêu chí độc lập**: liên quan đến giá cổ phiếu tăng/giảm, đề cập công ty cụ thể, liên quan đến M&A, v.v. Với mỗi tiêu chí, câu trả lời là Yes hoặc No. Độ đo: **Trung bình Weighted F1 qua 9 lớp**.

**5. ConvFinQA** — Conversational Financial QA: Tác vụ **khó nhất**. Mô hình phải đọc hiểu **bảng số liệu tài chính** (được làm phẳng thành text), theo dõi **hội thoại đa lượt**, rồi sinh ra **phương trình toán học** chính xác. Ví dụ: Revenue 2020 = 380M, 2021 = 450M → mô hình phải sinh '(450 - 380) / 380 = 0.1842' với dung sai 10⁻². Độ đo: **Exact Match**.

Phía dưới, chúng em chia dữ liệu thành hai nhóm:
- **Tác vụ Phân loại** (FPB, FiQA_SA, Headline): đánh giá bằng cách so sánh log-probability của các phương án.
- **Tác vụ Sinh văn bản** (NER, ConvFinQA): đánh giá bằng cách sinh tự hồi quy rồi so sánh chuỗi."

---

# SLIDE 7: CÂU HỎI NGHIÊN CỨU & GIẢ THUYẾT

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Đề tài đặt ra **3 câu hỏi nghiên cứu**:

**RQ1:** Chuyển hóa văn bản thô → Đọc hiểu có hiệu quả hơn DAPT truyền thống không? Và liệu nó có bảo toàn được năng lực instruction-following không?

**RQ2:** Đây là câu hỏi trọng tâm — **TRM với chỉ ~7 triệu tham số có thể đạt hiệu năng cạnh tranh với LLMs hàng tỷ tham số hay không?** Nếu có thì ở mức nào?

**RQ3:** Các thành phần kiến trúc bổ sung — MoA, Numerical Projector, Deep Supervision — mỗi thành phần đóng góp cụ thể gì?

**Giả thuyết khoa học** của chúng em: Sự kết hợp giữa **(i)** kỹ nghệ dữ liệu qua Đọc hiểu — giúp cung cấp ngữ cảnh có cấu trúc và bảo toàn tương tác — và **(ii)** kiến trúc suy luận đệ quy — cho phép chia nhỏ bài toán phức tạp thành chuỗi các bước suy luận đơn giản — sẽ mang lại hiệu năng vượt trội so với việc dùng riêng lẻ. Đặc biệt, cơ chế đệ quy + Giám sát Sâu cho phép mô hình siêu nhỏ thực hiện suy luận đa bước **mà không tăng số tham số**."

---

# ═══════════════════════════════════════════════
# CHƯƠNG 2: KHẢO SÁT HIỆN TRẠNG (~8 phút)
# ═══════════════════════════════════════════════

---

# SLIDE 8: LLMs VÀ THÍCH ỨNG MIỀN

> **[Thời gian: ~3 phút]**

**Lời nói:**

"Trong phần khảo sát hiện trạng, chúng ta điểm qua **4 hướng tiếp cận chính** để thích ứng LLMs vào miền chuyên biệt:

**Hướng 1 — Training from scratch:** Huấn luyện mô hình từ con số không trên dữ liệu chuyên ngành. Đại diện là BloombergGPT — huấn luyện trên 363 tỷ token tài chính riêng. Chi phí cực lớn — không khả thi cho nghiên cứu học thuật.

**Hướng 2 — Instruction Fine-tuning:** Huấn luyện tinh chỉnh bằng các cặp (instruction, response) do chuyên gia soạn. Hiệu quả cao nhưng **phụ thuộc vào nhãn thủ công đắt đỏ**.

**Hướng 3 — RAG (Retrieval-Augmented Generation):** Truy xuất tài liệu liên quan rồi đưa vào prompt. Ưu điểm là không cần huấn luyện lại, nhưng **không nâng cấp nội tại** — mô hình vẫn 'dốt' như cũ, chỉ được cho thêm tài liệu.

**Hướng 4 — DAPT (Domain-Adaptive Pre-Training):** Tiếp tục pre-train mô hình trên dữ liệu miền. Chi phí vừa phải nhưng gây ra **Quên thảm khốc (Catastrophic Forgetting)** — mô hình mất khả năng hiểu prompt, không thể tương tác kiểu hỏi-đáp.

**Khoảng trống nghiên cứu:** DAPT rẻ nhưng mất tương tác. Từ đó nảy sinh ý tưởng: thay vì cho mô hình đọc văn bản thô (next-token prediction đơn thuần), ta chuyển thành **bài tập Đọc hiểu** — mô hình vừa nạp kiến thức vừa giữ được prompting."

---

# SLIDE 9: THÍCH ỨNG QUA ĐỌC HIỂU (CHENG ET AL., 2024)

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Ý tưởng Thích ứng qua Đọc hiểu đến từ công trình của Cheng et al. (2024) — AdaptLLM. Thay vì cho mô hình continual pre-train trên raw text, họ chuyển văn bản thô thành dạng Reading Comprehension gồm **6 loại tác vụ** được khai phá tự động bằng Regex:

1. **NLI** — Suy luận Ngôn ngữ Tự nhiên
2. **Common Reasoning** — Suy luận Nhân-quả
3. **Paraphrase Detection** — Phát hiện câu diễn giải
4. **Word-to-Text** — Sinh câu từ từ vựng chuyên ngành
5. **Summarization** — Tóm tắt văn bản
6. **Text Completion** — Hoàn thành văn bản

Ví dụ cụ thể: Với đoạn văn 'Apple reported a revenue of $89.6B for Q2 2021, driven by strong iPhone sales', hệ thống sẽ tự động tạo ra:
- **Context:** đoạn văn trên
- **Question:** 'What drove the revenue growth for Apple in Q2 2021?'
- **Answer:** 'strong iPhone sales'

Kết quả: mô hình được pre-train trên dạng này vừa nạp kiến thức tài chính vừa **duy trì khả năng instruction-following**."

---

# SLIDE 10: SUY LUẬN ĐỆ QUY & GIÁM SÁT SÂU

> **[Thời gian: ~3 phút]**

**Lời nói:**

"Bây giờ đến ý tưởng thứ hai — **Suy luận Đệ quy**.

**Vấn đề:** Hầu hết LLMs sinh văn bản **single-pass** — một lần truyền qua mạng rồi ra kết quả. Nếu sai ở bước suy luận đầu tiên, sai sót sẽ tích lũy không thể sửa chữa.

**Giải pháp — Recursive Reasoning:** Ý tưởng rất đẹp — thay vì một lần truyền, mô hình duy trì **hai trạng thái**:
- **z** — trạng thái suy luận ẩn (latent reasoning state): giống như 'bộ nhớ làm việc' trong đầu bạn khi giải toán
- **y** — trạng thái dự đoán (draft prediction): giống 'bản nháp câu trả lời' mà bạn viết ra

Hai trạng thái này được truyền lặp đi lặp lại qua **cùng một** Transformer block. Mỗi vòng lặp, z được cập nhật trước (suy nghĩ sâu hơn), rồi y được cập nhật dựa trên z đã tinh chỉnh (sửa bản nháp). Phương trình tóm gọn:

$$\mathbf{z} \leftarrow \text{Net}(\mathbf{x}, \mathbf{y}, \mathbf{z}), \quad \mathbf{y} \leftarrow \text{Net}(\mathbf{y}, \mathbf{z})$$

Mời Thầy/Cô nhìn hình bên phải — đó là sơ đồ Recursive Reasoning Mechanism. Phần **z** có **m vòng lặp ẩn** (latent recursions), phần **y** có **1 bước cập nhật**, và toàn bộ quá trình trên được lặp lại **n lần** (Improvement Cycles). Sau mỗi lần lặp, tín hiệu **detach()** ngắt đồ thị tính toán, tránh bùng nổ gradient.

**Deep Supervision:** Thay vì chỉ tính loss ở cuối, mô hình tính loss tại **mỗi bước giám sát**, buộc từng bản nháp trung gian phải có chất lượng — tiết kiệm bộ nhớ đồng thời chống bùng nổ gradient."

---

# SLIDE 11: SO SÁNH CÁC PHƯƠNG PHÁP

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Bảng so sánh cho thấy lợi thế của TRM:
- **Chain-of-Thought (CoT):** Cần dữ liệu CoT riêng, tham số hàng tỷ, và **không có khả năng tự sửa lỗi** — chỉ sinh suy luận tuần tự.
- **HRM (Hierarchical Recursive Model):** Dùng **2 mạng riêng biệt** cho z và y — chi phí tham số lớn.
- **TRM (đề xuất):** Dùng **1 mạng duy nhất chia sẻ trọng số** cho cả z và y — chỉ **~7M tham số** — và **có khả năng tự sửa lỗi** qua nhiều vòng lặp.

Đóng góp của luận văn: kết hợp **Đọc hiểu** (nạp kiến thức) + **TRM** (suy luận đệ quy) = giải quyết đồng thời vấn đề bảo toàn tương tác và nâng cao logic, chi phí tối thiểu."

---

# ═══════════════════════════════════════════════
# CHƯƠNG 3: PHƯƠNG PHÁP ĐỀ XUẤT (~25 phút)
# ═══════════════════════════════════════════════

> **Đây là phần trọng tâm — chiếm ~25 phút.**

---

# SLIDE 12: KIẾN TRÚC AdaptTRM — TỔNG QUAN

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Mời Thầy/Cô nhìn hình kiến trúc tổng quan. Đây là toàn bộ pipeline xử lý của AdaptTRM, được phân biệt bằng hệ thống màu:
- **Xanh dương:** Input/Output layers
- **Xanh lá:** Embedding layers
- **Đỏ:** Bên trong Transformer Block
- **Tím:** Regularization (DeepNorm, LayerDrop)
- **Nâu:** Adapter/Numerical modules (MoA, Numerical Fusion)
- **Cam:** Quản lý trạng thái (State)

Luồng dữ liệu đi từ trái sang phải: Input → Embedding → State Initialization → Vòng lặp Đệ quy (trái tim của mô hình) → Output. Phần vòng lặp đệ quy ở giữa là phần phức tạp nhất — chúng em sẽ giải thích chi tiết từng thành phần."

---

# SLIDE 13: LUỒNG XỬ LÝ TỪ INPUT ĐẾN OUTPUT

> **[Thời gian: ~3 phút]**

**Lời nói:**

"Luồng xử lý gồm **4 bước chính**:

**Bước 1 — Input Layer:** Văn bản đầu vào được tokenize, rồi đi qua **Token Embedding** và **Position Embedding** để tạo ra biểu diễn tensor **x**. Nếu văn bản có chứa giá trị số — ví dụ '31.1 mn', '37.1 mn' — các con số này được trích xuất riêng và đi qua **Numerical Projector** để tạo ra embedding số **n**. Mỗi giá trị số vô hướng v được chuẩn hóa bằng tanh(v/1000) để giới hạn biên độ trong [-1, 1], giá trị phần trăm được chia cho 100 trước.

**Bước 2 — State Initialization:** Khác với mạng truyền thẳng thông thường, AdaptTRM khởi tạo **hai không gian trạng thái song song**: z₀ (working memory) và y₀ (draft prediction). Cả hai là **tham số học được** (learnable parameters), kích thước [1, 1, d], sẽ được mở rộng thành [B, T, d].

**Bước 3 — Recursive Processing:** Đây là 'trái tim' của mô hình. Bao gồm:
- Cập nhật **z** qua **m = R = 3** vòng lặp ẩn (latent recursions)
- Cập nhật **y** dựa trên z đã tinh chỉnh — **1 bước**
- Lặp lại toàn bộ trên **n = C × S = 9** lần (3 supervision steps × 3 improvement cycles)
- **Tổng:** M = S × C × (R+1) = 3 × 3 × 4 = **36 lần** qua Transformer — tạo ra mạng có **độ sâu hiệu dụng 36** mà chỉ dùng **một bộ tham số duy nhất**!

**Bước 4 — Output Layer:** Trạng thái y cuối cùng đi qua **Linear Head** — chia sẻ trọng số với Token Embedding (weight tying) — để tính phân phối xác suất trên toàn bộ vocabulary 50.000 token.

Triết lý thiết kế: *'Thay vì xếp chồng hàng chục lớp Transformer khác nhau, ta chỉ dùng vài lớp nhưng lặp nhiều lần để mô hình tự đào sâu suy nghĩ'*."

---

# SLIDE 14: CÁC THÀNH PHẦN CỐT LÕI TRONG TRANSFORMER BLOCK

> **[Thời gian: ~5 phút]**

**Lời nói:**

"Bây giờ chúng ta đi sâu vào **bên trong** Transformer Block. Mỗi lớp Transformer gồm 5 thành phần chính:

---

### ① RMSNorm (Pre-Norm)

Công thức:

$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \quad \text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}$$

Trong đó:
- **x ∈ ℝ^d** là vector đầu vào (d = 384)
- **ε = 10⁻⁶** là hằng số ổn định số học
- **γ ∈ ℝ^d** là trọng số học được, khởi tạo bằng vector toàn 1
- **⊙** là phép nhân Hadamard (element-wise)

**Tại sao dùng RMSNorm thay cho LayerNorm?** LayerNorm truyền thống cần tính cả **trung bình** và **độ lệch chuẩn**. RMSNorm bỏ hoàn toàn bước tính trung bình — theo nghiên cứu của Zhang và Sennrich (2019), bước mean-centering **không đóng góp đáng kể** vào tính ổn định, nhưng gây thêm chi phí tính toán.

**Pre-Norm** nghĩa là RMSNorm được áp dụng **trước** mỗi sub-layer (Attention và FFN), không phải sau — chiến lược này ổn định gradient tốt hơn Post-Norm, đặc biệt quan trọng khi mạng được lặp đệ quy nhiều lần.

---

### ② RoPE — Rotary Position Embedding

Chiều đặc trưng d_h (head dimension) được chia thành d_h/2 cặp. Mỗi cặp (x₂ᵢ, x₂ᵢ₊₁) được **xoay một góc** phụ thuộc vào vị trí t. Tần số xoay:

$$\theta_i = 10000^{-2i/d_h}, \quad i = 0, 1, \ldots, d_h/2 - 1$$

Phép xoay tại vị trí t:

$$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(t\theta_i) & -\sin(t\theta_i) \\ \sin(t\theta_i) & \cos(t\theta_i) \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$

**Tính chất quan trọng:** Tích vô hướng giữa q' và k' sau RoPE chỉ phụ thuộc vào **khoảng cách tương đối** (t_q - t_k), không phụ thuộc vị trí tuyệt đối → tổng quát hóa tốt trên chuỗi dài.

Trong cài đặt, các giá trị cos và sin được **tính trước** (pre-compute) và cache cho mọi vị trí từ 0 đến max_seq_len - 1. Phép toán vector hóa:

$$\mathbf{q}' = \mathbf{q} \odot \cos + \text{rotate\_half}(\mathbf{q}) \odot \sin$$

---

### ③ Causal Self-Attention (Đa đầu)

Với đầu vào X ∈ ℝ^{B×T×d}:

**Bước 1 — Chiếu tuyến tính:**
$$[\mathbf{Q}; \mathbf{K}; \mathbf{V}] = \mathbf{X}\mathbf{W}_{qkv}$$
Với GQA: Q và KV chiếu riêng, n_kv < n_h, các nhóm head chia sẻ cùng K và V.

**Bước 2 — Áp dụng RoPE** lên Q và K.

**Bước 3 — Tính điểm Attention:**
$$\mathbf{A} = \text{softmax}\left(\frac{\mathbf{QK}^T}{\sqrt{d_h}} + \mathbf{M}_{\text{causal}} + \mathbf{M}_{\text{pad}}\right)\mathbf{V}$$

Trong đó:
- M_causal: ma trận tam giác trên với -∞ tại vị trí j > i (causal mask)
- M_pad: mask cho các token đệm, shape [B, 1, 1, T]
- Sau softmax, dùng nan_to_num thay NaN bằng 0

**Bước 4 — Chiếu đầu ra:**
$$\text{MultiHead}(\mathbf{X}) = \text{Concat}(\mathbf{A}_1, \ldots, \mathbf{A}_{n_h})\mathbf{W}_o$$

Cấu hình: n_h = 6 heads, d_h = 384/6 = 64 chiều mỗi head, n_kv = 2 (GQA).

---

### ④ SwiGLU FFN

$$\text{SwiGLU}(\mathbf{x}) = \mathbf{W}_2\Big(\underbrace{\text{SiLU}(\mathbf{W}_1\mathbf{x})}_{\text{nhánh kích hoạt}} \odot \underbrace{\mathbf{W}_3\mathbf{x}}_{\text{nhánh cổng}}\Big)$$

Trong đó:
- **W₁ ∈ ℝ^{d_ff × d}** và **W₃ ∈ ℝ^{d_ff × d}**: hai chiếu song song. W₁ đi qua SiLU, W₃ đóng vai trò cổng điều khiển.
- **W₂ ∈ ℝ^{d × d_ff}**: chiếu ngược về không gian ban đầu.
- **SiLU(x) = x · σ(x)**: hàm kích hoạt mượt, self-gated, gradient **không bao giờ bằng không**.
- d_ff = ⌊8/3 × d⌋ = ⌊8/3 × 384⌋ = **1024** (theo chuẩn LLaMA).
- Tất cả các ma trận **không có bias** (giảm tham số).

**So với ReLU FFN truyền thống:** SwiGLU dùng 3 ma trận nhưng d_ff nhỏ hơn (8d/3 thay vì 4d) → tổng tham số gần tương đương nhưng biểu diễn phi tuyến **phong phú hơn nhiều**.

---

### ⑤ DeepNorm + LayerDrop

**DeepNorm:** Điều chỉnh hệ số trong residual connection:
$$\mathbf{x}_{\text{out}} = \mathbf{x}_{\text{in}} + \alpha \cdot \text{SubLayer}\big(\text{RMSNorm}(\mathbf{x}_{\text{in}})\big)$$
$$\alpha = (2N)^{1/4}, \quad \beta = (2N)^{-1/4}$$

Với N = 6 (số lớp hiệu dụng): α ≈ 1.86, β ≈ 0.54. Ý nghĩa: α > 1 tăng cường tín hiệu residual (giúp gradient lan truyền ngược dễ hơn), β < 1 giảm biên độ đầu ra sub-layer (tránh phát tán quá mạnh).

Ngoài ra, các lớp có chỉ số **lẻ** dùng khởi tạo **ReZero**: α bắt đầu bằng 0 rồi được học dần, giúp mạng ban đầu hoạt động như hàm đồng nhất (identity function).

**LayerDrop (Stochastic Depth):**
$$p_l = p_{\max} \cdot \frac{l}{L-1}, \quad p_{\max} = 0.15$$

Lớp đầu tiên (l=0) có p₀ = 0 (luôn giữ), lớp cuối có p = 0.15 (bị bỏ 15% thời gian). Khi bỏ qua, đầu ra chia cho (1 - p_l) để duy trì kỳ vọng. Khi inference, tất cả lớp đều giữ."

---

# SLIDE 15: MoA & NUMERICAL MODULES

> **[Thời gian: ~4 phút]**

**Lời nói:**

"Slide này trình bày **hai module bổ trợ** quan trọng:

---

### Mixture-of-Adapters (MoA)

MoA được thiết kế để tăng cường khả năng **đa nhiệm** — vì mô hình phải học 5 tác vụ rất khác nhau cùng lúc. MoA lấy cảm hứng từ Mixture-of-Experts (MoE) nhưng đơn giản hóa cho quy mô nhỏ.

Mỗi module MoA gồm **E = 4 chuyên gia adapter** và **1 bộ định tuyến (router)**. Mỗi chuyên gia có kiến trúc **bottleneck**:

$$\text{Expert}_e(\mathbf{x}) = \mathbf{W}_e^{\uparrow}\Big(\text{SiLU}\big(\mathbf{W}_e^{\downarrow}\mathbf{x}\big)\Big)$$

- **W_e↓ ∈ ℝ^{(d/4) × d}**: chiếu xuống (down-projection), giảm từ d = 384 xuống d/4 = 96
- **W_e↑ ∈ ℝ^{d × (d/4)}**: chiếu lên (up-projection), trả về d = 384
- **W_e↑ khởi tạo bằng ma trận toàn 0** → đầu ra ban đầu = 0, MoA không ảnh hưởng mạng chính khi bắt đầu

Bộ định tuyến tính trọng số softmax:
$$\mathbf{w} = \text{softmax}(\mathbf{W}_r\mathbf{x} + \mathbf{b}_r)$$

Đầu ra cuối cùng:
$$\text{MoA}(\mathbf{x}) = \sum_{e=1}^{E} w_e \cdot \text{Expert}_e(\mathbf{x})$$

MoA được chèn **mỗi k = 2 lớp** (tại lớp 0, 2, 4, ...). Đầu ra nhân với hệ số **s_adapter** (khởi tạo = 0, học được qua huấn luyện).

---

### Numerical Projector & Fusion

Trong tài chính, **con số mang ý nghĩa quyết định** — giá cổ phiếu, tỷ lệ phần trăm, doanh thu. Hai module này xử lý chuyên biệt thông tin số:

**Numerical Projector** — từ scalar → vector d chiều:
$$\text{NP}(\mathbf{v}) = \text{MLP}(\mathbf{v}) \odot \sigma(\mathbf{W}_g \text{MLP}(\mathbf{v}))$$

MLP gồm 2 lớp tuyến tính với SiLU ở giữa, cổng sigmoid tự điều chỉnh biên độ.

**Numerical Fusion** — kết hợp **n** vào trạng thái suy luận **z**:
$$\text{NF}(\mathbf{z}, \mathbf{n}) = \mathbf{z} + \sigma(\mathbf{W}'_g\mathbf{z}) \odot \text{MLP}([\mathbf{z}; \mathbf{n}])$$

- [z; n] là phép ghép nối (concatenation) theo chiều đặc trưng
- Cổng sigmoid σ(W'_g z) cho phép mô hình **tự quyết định mức độ tích hợp** thông tin số vào trạng thái suy luận

Quá trình trích xuất số: mỗi token được decode ngược, kiểm tra bằng regex, giá trị % chia 100, chuẩn hóa tanh(v/1000)."

---

# SLIDE 16: CƠ CHẾ SUY LUẬN ĐỆ QUY — CHI TIẾT

> **[Thời gian: ~4 phút]**

**Lời nói:**

"Đây là slide quan trọng nhất — mô tả chi tiết **Thuật toán LatentRecursion**:

### Thuật toán LatentRecursion (Pseudocode)

```
PROCEDURE LatentRecursion(x, y, z, n, M_pad):
  // Bước 1: Cập nhật z qua R = 3 vòng lặp ẩn
  FOR r = 1 TO R:
    c ← W_xyz [x; y; z]           // Ghép nối + chiếu: 3d → d
    Δz ← f_θ(c, M_pad)            // Truyền qua Transformer f_θ
    z ← z + g · Δz                // g = 1/√R ≈ 0.577
    IF n ≠ null:
      z ← NumericalFusion(z, n)   // Tích hợp thông tin số
  
  // Bước 2: Cập nhật y
  c' ← W_yz [y; z]                // Ghép nối + chiếu: 2d → d
  y ← f_θ(c', M_pad)              // CÙNG mạng f_θ, chia sẻ trọng số
  RETURN y, z
```

**Giải thích từng bước:**

**Bước 1 — Cập nhật z (R = 3 lần):**
- Input: nối [x; y; z] thành vector 3d = 3 × 384 = 1152 chiều
- Chiếu xuống d = 384 bằng ma trận W_xyz ∈ ℝ^{d × 3d}
- Truyền qua **cùng một** mạng Transformer f_θ (toàn bộ 3 lớp)
- Cập nhật: **z ← z + (1/√R) · Δz**

**Tại sao dùng hệ số g = 1/√R?** Đây là kỹ thuật lấy cảm hứng từ **lý thuyết khởi tạo Xavier**. Sau R lần cộng dồn, phương sai tổng cộng sẽ là R × g² × Var(Δz) = R × (1/R) × Var(Δz) = Var(Δz). Nghĩa là **phương sai được giữ nguyên** bất kể lặp bao nhiêu lần!

**NumericalFusion bên trong vòng lặp:** Thông tin số học được bơm vào z ở **mỗi** vòng lặp, không chỉ lần đầu — cho phép mô hình tinh chỉnh suy luận số học qua nhiều bước.

**Bước 2 — Cập nhật y (1 bước):**
- Nối [y; z] thành 2d = 768 chiều → chiếu xuống d = 384
- Truyền qua **cùng f_θ** → y mới

### Key Insight: One Network is Better Than Two

**Weight Sharing** — cả bước cập nhật z và y đều dùng **cùng một** mạng f_θ. Điều này:
- Giảm **50% tham số** so với HRM (dùng 2 mạng riêng)
- **Chống overfitting** — ít tham số = ít rủi ro quá khớp
- Mô hình chỉ cần **~7 triệu tham số** cho toàn bộ quá trình"

---

# SLIDE 17: GIÁM SÁT SÂU (DEEP SUPERVISION) & HUẤN LUYỆN

> **[Thời gian: ~5 phút]**

**Lời nói:**

"Bây giờ đến phần **Giám sát Sâu** — cơ chế giúp mô hình đệ quy khả thi về mặt bộ nhớ.

### Thuật toán DeepSupervision — Forward Pass Huấn luyện

```
PROCEDURE ForwardTrain(input_ids, targets, S=3, C=3):
  x ← TokenEmb(input_ids) + PosEmb(positions)
  y ← y₀.expand(B, T, d)
  z ← z₀.expand(B, T, d)
  L_total ← 0
  
  FOR s = 1 TO S:    // S = 3 bước giám sát
    // ➊ Chạy C-1 = 2 chu kỳ KHÔNG tính gradient
    torch.no_grad():
      FOR c = 1 TO C-1:
        y, z ← LatentRecursion(x, y, z)
    
    // ➋ Chu kỳ cuối CÓ tính gradient
    y, z ← LatentRecursion(x, y, z)
    logits ← W_out · y
    
    // ➌ Tính loss
    L_CE ← CrossEntropy(logits, targets, ignore=-100)
    L_halt ← BCEWithLogits(halt_head(ȳ), accuracy)
    L_total ← L_total + L_CE + 0.1 · L_halt
    
    // ➍ Ngắt đồ thị tính toán
    y ← y.detach()
    z ← z.detach()
  
  RETURN L_total / S
```

**Giải thích chi tiết từng phần:**

**➊ Chiến lược tiết kiệm bộ nhớ:** Mỗi bước giám sát có C = 3 chu kỳ cải thiện. Trong đó **C-1 = 2 chu kỳ đầu** chạy với `torch.no_grad()` — hoàn toàn **miễn phí bộ nhớ GPU** vì không cần lưu computation graph. Chỉ **chu kỳ cuối cùng** mới bật gradient. Kết quả: chỉ **1/3** phép tính cần lưu graph!

**➋ Chu kỳ cuối có gradient:** Đây là chu kỳ duy nhất tạo ra gradient thực sự. Trạng thái z và y lúc này đã được tinh chỉnh qua 2 chu kỳ trước đó (dù không có gradient, mạng vẫn chạy forward pass bình thường).

**➌ Hàm mất mát tổng hợp:**

$$\mathcal{L}^{(s)} = \mathcal{L}_{\text{CE}}^{(s)} + 0.1 \cdot \mathcal{L}_{\text{halt}}^{(s)}$$

$$\mathcal{L}_{\text{total}} = \frac{1}{S}\sum_{s=1}^{S} \mathcal{L}^{(s)}$$

- **L_CE** — Cross-Entropy Loss: tính trên **phần câu trả lời** (answer-only). Các token câu hỏi được gán ignore_index = -100, bị loại khỏi tính loss. Về bản chất, đây là **Maximum Likelihood Estimation**:

$$\mathcal{L}_{\text{CE}}(\theta) = -\frac{1}{K}\sum_{t=1}^{K} \log P_\theta(y_t \mid y_{<t}, X)$$

- **L_halt** — Binary Cross-Entropy: huấn luyện **tín hiệu dừng sớm** (halt signal). Target = tỷ lệ token đúng tại bước hiện tại. Nếu mô hình đã dự đoán đúng nhiều → halt signal cao → không cần thêm vòng đệ quy khi inference. Hệ số λ_halt = 0.1, giữ thấp để không lấn át L_CE.

**➍ detach() — Ngắt đồ thị:** Sau mỗi bước giám sát, `y.detach()` và `z.detach()` **ngăn gradient lan truyền ngược** qua các bước trước. Điều này quan trọng sống còn — nếu không detach, gradient phải đi ngược qua **toàn bộ 36 lần truyền** qua Transformer, gây:
- Bùng nổ gradient (exploding gradients)
- Tiêu thụ bộ nhớ GPU vô hạn (cần lưu activation của cả 36 lần)"

---

# SLIDE 18: GIAI ĐOẠN 1 — RAW → ĐỌC HIỂU

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Giai đoạn 1 được cài đặt trong file `raw2read.py`. Thuật toán:

```
PROCEDURE ConvertToRC(raw_text, domain):
  title ← dòng đầu tiên
  content ← phần còn lại, truncate xuống max_len - 200 token
  sentences ← pySBD.segment(content)    // Phân đoạn câu
  
  FOR EACH type IN {NLI, CommonReason, Paraphrase, 
                     Word2Text, Summarization, TextCompletion}:
    tasks[type] ← type.mine(content, domain, title, sentences)
  
  rc_text ← format_recomprehension(tasks)
  RETURN rc_text
```

Xử lý **song song** bằng `process_map` với chunk 8192 — tối ưu tốc độ trên tập dữ liệu lớn."

---

# SLIDE 19: CẤU HÌNH SIÊU THAM SỐ

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Bảng bên trái — cấu hình kiến trúc:
- d = 384 chiều ẩn
- n_h = 6 head Attention, mỗi head có d_h = 64 chiều
- n_L = 3 lớp cơ sở, nhưng **độ sâu hiệu dụng N_eff = 6** nhờ weight sharing giữa 2 nửa (3 lớp × 2)
- R = 3 latent recursions, C = 3 improvement cycles, S = 3 supervision steps
- Vocabulary size = 50.000 (GPT-2 tokenizer)

Bảng bên phải — cấu hình huấn luyện:
- Batch size = 4 (nhỏ — do giới hạn VRAM)
- Learning rate = 1.5 × 10⁻⁴
- Weight decay = 0.01
- Gradient clipping = 1.0 — rất quan trọng cho mạng đệ quy
- 300 bước warmup tuyến tính
- Dropout = 0.1, FP16 mixed precision

**Tổng tham số:** ~7 triệu. **Độ sâu hiệu dụng:** M = 3 × 3 × (3+1) = **36 lần** qua Transformer — tương đương mạng 36 lớp nhưng chỉ cần tham số của ~3 lớp!

### Vòng lặp Huấn luyện Tổng thể (Training Loop)

```
PROCEDURE TrainAdaptTRM(D_train, E_max, η₀, T_w):
  Khởi tạo mô hình θ, AdamW optimizer (wd = 0.01)
  t ← 0, L_best ← +∞, patience_count ← 0
  
  FOR epoch = 1 TO E_max:
    FOR EACH batch B ∈ D_train:
      t ← t + 1
      η_t ← CosineWithWarmup(η₀, t, T_w, T_max)
      L ← ForwardTrain(B.input_ids, B.labels, S, C)
      
      IF L is not NaN/±∞:
        ∇θ ← backward(L)                    // FP16
        ∇θ ← clip_grad_norm(∇θ, max=1.0)    // Gradient Clipping
        θ ← θ - η_t · AdamW(∇θ)             // Cập nhật tham số
    
    IF L_epoch < L_best - δ:     // δ = 0.005
      L_best ← L_epoch; lưu checkpoint
      patience_count ← 0
    ELSE:
      patience_count += 1
    
    IF L_epoch ≤ L_target OR patience_count ≥ P:
      BREAK    // Dừng sớm
```

**Lịch trình Cosine Annealing với Warmup:**

$$\eta_t = \begin{cases} \frac{t}{T_w}\eta_0 & \text{nếu } t < T_w = 300 \\ \frac{1}{2}\eta_0\Big(1 + \cos\Big(\pi\frac{t - T_w}{T_{\max} - T_w}\Big)\Big) & \text{nếu } t \geq T_w \end{cases}$$

Tăng tuyến tính từ 0 → η₀ trong 300 bước đầu, sau đó giảm dần theo cosine.

**Tốc độ học theo độ sâu:** Các lớp gần đầu ra dùng η₀, các lớp sâu hơn dùng η₀ × 0.85^(L-l) — giảm dần để các lớp sâu ổn định hơn. Riêng adapter, embedding, và output luôn dùng η₀.

**Tại sao dùng AdamW thay vì Adam?** AdamW tách biệt weight decay khỏi moment:

$$\theta_t = \theta_{t-1} - \eta_t\left(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda\theta_{t-1}\right)$$

Việc đưa λθ ra ngoài phân thức ∛v̂ là can thiệp toán học quan trọng: phạt **trực tiếp** và **đồng đều** lên tất cả trọng số, tránh overfitting cho mô hình nhỏ."

---

# SLIDE 20: THUẬT TOÁN TRANSFORMER BLOCK TỔNG HỢP

> **[Thời gian: ~3 phút]**

**Lời nói:**

"Tổng hợp lại, luồng xử lý qua một Transformer Block:

```
PROCEDURE TransformerBlock(x, p_drop, M_pad):
  r ← x                              // Lưu residual
  x ← RMSNorm₁(x)                    // Pre-Norm
  x ← CausalSelfAttention(x, M_pad) · β   // Attention + DeepNorm scale β
  x ← Dropout(x)
  x ← r + α · x                      // Residual + DeepNorm scale α
  x ← DropPath(x, p_drop)            // LayerDrop
  
  r ← x                              // Lưu residual cho FFN
  x ← RMSNorm₂(x)                    // Pre-Norm
  x ← SwiGLU(x) · β                  // FFN + DeepNorm scale β
  x ← Dropout(x)
  x ← r + α · x
  x ← DropPath(x, p_drop)
  
  IF lớp hiện tại là adapter layer:   // Mỗi k=2 lớp
    x ← x + s_adapter · MoA(x)       // s_adapter khởi tạo = 0
  
  RETURN x
```

**Điểm đáng chú ý:**
1. **Pre-Norm** trước cả Attention và FFN
2. **β nhân vào đầu ra sub-layer**, **α nhân vào residual** (DeepNorm)
3. **DropPath** sau mỗi residual connection
4. **MoA injection** ở cuối, với s_adapter = 0 ban đầu → mạng bắt đầu như thể không có adapter

### Góc nhìn Toán học Sâu — ODE Dynamics

Quá trình đệ quy có bản chất là phép **rời rạc hóa Euler** của phương trình vi phân thường (ODE):

$$\mathbf{z}_{t+1} = \mathbf{z}_t + \gamma \cdot f_\theta(\mathbf{z}_t, \mathbf{x})$$

Đây chính là Forward Euler Discretization của:

$$\frac{d\mathbf{z}(\tau)}{d\tau} = f_\theta(\mathbf{z}(\tau), \mathbf{x})$$

Mô hình lặp R vòng = tích phân số học ODE từ τ = 0 đến τ = R·γ. Theo **Định lý Điểm bất động Banach**, nếu ánh xạ cập nhật là **toán tử co** (contraction mapping), chuỗi z_t **hội tụ** về điểm bất động duy nhất z* — biểu diễn câu trả lời ổn định.

### Định lý Biểu diễn Phổ quát (UAT) trong Không gian Đệ quy

Mặc dù d = 384 rất hẹp, AdaptTRM đạt được khả năng biểu diễn phổ quát dựa trên **Depth-based UAT**:

$$\mathcal{F}(x) = (\mathcal{H}_\theta^{(R)} \circ \mathcal{H}_\theta^{(R-1)} \circ \ldots \circ \mathcal{H}_\theta^{(1)})(x)$$

Sai số xấp xỉ ε **suy giảm theo cấp số nhân** với độ sâu R — giải thích tại sao mô hình nhỏ vẫn giải được các tác vụ tính toán chuỗi."

---

# ═══════════════════════════════════════════════
# CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM (~10 phút)
# ═══════════════════════════════════════════════

---

# SLIDE 21: MÔI TRƯỜNG THÍ NGHIỆM

> **[Thời gian: ~1 phút]**

**Lời nói:**

"Toàn bộ thực nghiệm chạy trên **Kaggle Notebooks**:
- GPU: 2 × NVIDIA Tesla T4, tổng 32 GB VRAM
- Model Parallel được bật — phân bổ tính toán trên cả 2 GPU
- RAM 13 GB, Intel Xeon 2 vCPU
- Framework: PyTorch 2.x, HuggingFace Transformers + Datasets + Accelerate
- Quản lý cấu hình bằng **Hydra** (YAML)
- FP16 mixed precision để tối ưu VRAM"

---

# SLIDE 22: MÔ TẢ DỮ LIỆU THỰC NGHIỆM

> **[Thời gian: ~1 phút]**

**Lời nói:**

"Bảng này tóm tắt lại 5 bộ dữ liệu với cấu hình chi tiết hơn — bao gồm cột Mô tả. Tokenization dùng GPT-2 (vocab 50K), max length 1024 token cho huấn luyện, 2048 cho đánh giá. Truncation từ bên trái để ưu tiên giữ phần cuối (thường chứa câu hỏi quan trọng nhất)."

---

# SLIDE 23: KẾT QUẢ TỔNG HỢP

> **[Thời gian: ~3 phút]**

**Lời nói:**

"Đây là bảng kết quả chính — chia thành 3 nhóm:

**Nhóm 1 — Benchmark (LLMs hàng tỷ tham số):**
- LLaMA 7B: FPB 55.9%, FiQA_SA 69.2%, Headline 77.7%
- AdaptLLM 7B (có đọc hiểu): FPB 62.5%, FiQA_SA 72.1%, Headline 81.4%
- MobiLlama 1B (nhỏ nhất nhóm benchmark): FPB 40.99%, FiQA_SA 56.1%, Headline 66.6%

**Nhóm 2 — Thử nghiệm Khám phá:**
- AdaptTRM 26M: FPB 12.1%, FiQA_SA 47.9%
- Width Scaling: FPB **44.1%** (cao nhất trong nhóm nhỏ!) nhưng FiQA_SA chỉ 0.97%
- Depth Scaling 160M: kết quả không ổn định

**Nhóm 3 — Đề xuất (Tiny Models):**
- Baseline v5 (nhỏ): FPB 13.2%, FiQA_SA 47.9%, Headline **23.5%**
- **AdaptTRM v6 (đề xuất): FPB 11.8%, FiQA_SA 48.2%, Headline 62.6%**

Con số **đáng chú ý nhất**: Headline **tăng từ 23.5% → 62.6%** — tăng **+166%** so với baseline v5! Và 62.6% **tiệm cận rất gần** MobiLlama 1B (66.6%) — trong khi AdaptTRM v6 có ít hơn **~140 lần** tham số!"

---

# SLIDE 24: SO SÁNH TRỰC QUAN (BIỂU ĐỒ)

> **[Thời gian: ~1 phút]**

**Lời nói:**

"Biểu đồ này minh họa trực quan sự so sánh. Các cột xanh (LLMs) cao hơn đáng kể trên FPB, nhưng trên Headline, cột xanh lá (AdaptTRM v6) **gần bằng** cột MobiLlama — một kết quả rất ấn tượng cho mô hình siêu nhỏ."

---

# SLIDE 25: PHÂN TÍCH KẾT QUẢ

> **[Thời gian: ~4 phút]**

**Lời nói:**

"Chúng ta phân tích kỹ hơn:

### Điểm mạnh:

✅ **v6 >> v5 trên Headline:** 23.5% → 62.6% (+166%). Đây là bằng chứng mạnh nhất cho hiệu quả của cơ chế đệ quy. Headline là tác vụ **đa lớp phức tạp** (9 tiêu chí), yêu cầu mô hình phải biểu diễn được nhiều khái niệm độc lập. Suy luận đệ quy + MoA giúp mô hình nhỏ **phân chia không gian biểu diễn** hiệu quả qua nhiều vòng lặp.

✅ **FiQA_SA: 48.2%** — vượt nhẹ baseline v5 (47.9%). Cải thiện nhỏ nhưng ổn định.

✅ **Tiệm cận MobiLlama 1B trên Headline** (62.6% vs 66.6%) — dù ít hơn ~140× tham số. Điều này **xác nhận RQ2**: mô hình ~7M tham số **hoàn toàn có thể cạnh tranh** trên classification tasks.

### Hạn chế:

❌ **FPB: 11.8%** — thấp hơn v5 (13.2%). Đây là hiện tượng **prediction collapse** — mô hình hội tụ cục bộ vào một cấu hình bỏ qua hoàn toàn 1 nhãn (thường là nhãn thiểu số). Nguyên nhân: nhãn neutral chiếm đa số trong FPB, khi mô hình nhỏ bị quá tải bởi multi-task gradient xung đột → nó 'lười' và chỉ predict nhãn majority.

❌ **NER và ConvFinQA:** Điểm số rất thấp (< 1%). Mô hình nhỏ không đủ **vocab capacity** để sinh chuỗi văn bản chính xác, và không thể mô phỏng một 'máy tính bỏ túi' cho phép tính chính xác đến 2 chữ số thập phân.

### Trả lời RQ2:

Mô hình ~7M tham số đạt hiệu năng **cạnh tranh** trên **classification tasks** (FiQA_SA, Headline), tiệm cận LLMs 1B params trên Headline, **xác nhận tính khả thi** của suy luận đệ quy siêu nhỏ."

---

# ═══════════════════════════════════════════════
# CHƯƠNG 5: KẾT LUẬN & HƯỚNG PHÁT TRIỂN (~7 phút)
# ═══════════════════════════════════════════════

---

# SLIDE 26: KẾT LUẬN

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Tổng kết **những gì đã đạt được**:

✅ **Pipeline end-to-end hoàn chỉnh:** Raw Text → Reading Comprehension → SFT → Multi-Task Evaluation — tất cả được tự động hóa.

✅ **Kiến trúc AdaptTRM (~7M params):** Suy luận đệ quy + Giám sát sâu + MoA + Numerical Projector/Fusion — một hệ thống kỹ thuật đầy đủ.

✅ **Hiệu năng cạnh tranh:** FiQA_SA 48.2%, Headline 62.6% — tiệm cận MobiLlama 1B.

✅ **Lợi thế cốt lõi:** Tiết kiệm >99% tham số so với LLMs truyền thống.

**Hạn chế cần thừa nhận:**
- Sinh chuỗi chính xác hạn chế (NER, ConvFinQA)
- Xung đột gradient đa nhiệm (FPB collapse)
- Vocab capacity không đủ cho tác vụ sinh văn bản dài"

---

# SLIDE 27: HƯỚNG PHÁT TRIỂN TƯƠNG LAI

> **[Thời gian: ~3 phút]**

**Lời nói:**

"Bốn hướng phát triển chính:

**1. Tool-Use / Agentic AI:** Thay vì ép TRM thành 'máy tính bỏ túi', huấn luyện TRM làm **tác tử (agent)** — sinh ra lệnh gọi hàm API, máy tính bên ngoài xử lý tính toán → giải quyết ConvFinQA. Đây là xu hướng AI Agent rất hot hiện nay.

**2. Tích hợp RAG:** Truy xuất tri thức tài chính thời gian thực → giảm gánh nặng ghi nhớ cho mô hình nhỏ → cải thiện NER.

**3. Dynamic Routing MoA:** Thay bộ định tuyến tuyến tính đơn giản bằng cơ chế phức tạp hơn → phân luồng gradient hiệu quả hơn → giảm xung đột đa nhiệm trên FPB.

**4. Kỹ thuật nâng cao:** Curriculum learning (học từ dễ đến khó), Focal loss (tập trung vào mẫu khó), Task-specific loss weighting → xử lý mất cân bằng lớp.

Tầm nhìn: *'Nền móng vững chắc cho thế hệ mô hình ngôn ngữ chuyên biệt: nhỏ gọn, hiệu quả cao, chi phí thấp, giải trình logic rõ ràng'*."

---

# SLIDE 28: TÓM TẮT ĐÓNG GÓP

> **[Thời gian: ~2 phút]**

**Lời nói:**

"Bốn đóng góp chính:

**1. Phương pháp luận kết hợp tiên phong:** Pipeline AdaptLLM + TRM — lần đầu tiên kết hợp Đọc hiểu (nạp kiến thức) với Suy luận Đệ quy (nâng cao logic) trong cùng một hệ thống.

**2. Cải tiến kiến trúc:** TinyRecursiveModel chuyên biệt cho tài chính — với MoA, Numerical Projector/Fusion, DeepNorm, LayerDrop — mỗi thành phần đều có cơ sở toán học rõ ràng.

**3. Hệ thống end-to-end:** Từ tiền xử lý → huấn luyện → đánh giá — mã nguồn mở hoàn chỉnh.

**4. Kết quả thực nghiệm:** Chứng minh TRM ~7M tham số đạt hiệu năng cạnh tranh, mở hướng nghiên cứu thay thế LLMs khổng lồ bằng mô hình đệ quy chuyên biệt.

Mã nguồn đã được công khai."

---

# SLIDE 29: CẢM ƠN & Q&A

> **[Thời gian: ~30 giây → mở Q&A]**

**Lời nói:**

"Trên đây là toàn bộ nội dung trình bày của nhóm. Cảm ơn Quý Thầy/Cô đã lắng nghe. Nhóm sẵn sàng giải đáp mọi câu hỏi."

---

# ═══════════════════════════════════════════════
# 📋 PHỤ LỤC: CÁC CÂU HỎI CÓ THỂ GẶP & GỢI Ý TRẢ LỜI
# ═══════════════════════════════════════════════

### Q1: "Tại sao FPB lại thấp hơn v5?"
**A:** FPB bị **prediction collapse** do mất cân bằng lớp. Nhãn neutral chiếm đa số — khi multi-task gradient xung đột, mô hình nhỏ hội tụ cục bộ vào cấu hình bỏ qua 1 nhãn → Weighted F1 bị phạt nặng. Giải pháp: focal loss, class-balanced sampling, hoặc dynamic MoA routing.

### Q2: "Tại sao dùng 3 cho cả R, C, S?"
**A:** R = 3 là tradeoff giữa chi phí tính toán và sai số xấp xỉ ODE (nhiều bước Euler hơn = chính xác hơn). C = 3 để 2 chu kỳ miễn phí bộ nhớ + 1 chu kỳ có gradient — cân bằng giữa chất lượng suy luận và VRAM. S = 3 để Deep Supervision đủ tín hiệu giám sát mà không quá tải.

### Q3: "Weight sharing có bị giảm expressivity không?"
**A:** Theo Depth-based UAT, sai số xấp xỉ **giảm theo cấp số nhân** với số lần lặp R, bất kể weight sharing. Mạng 1 lớp lặp R lần có năng lực biểu diễn tương đương mạng R lớp khác nhau — với điều kiện hàm kích hoạt Lipschitz (SiLU thỏa mãn).

### Q4: "Tại sao không dùng LoRA thay cho MoA?"
**A:** LoRA rank-decompose **toàn bộ** ma trận W, không có cơ chế routing. MoA có **bộ định tuyến softmax** cho phép phân chia tài nguyên biểu diễn giữa các tác vụ — quan trọng khi 5 tác vụ rất khác nhau (classification vs generation).

### Q5: "Detach() ảnh hưởng chất lượng gradient thế nào?"
**A:** Detach tạo ra **truncated BPTT** — gradient bị chặn tại mỗi bước giám sát. Nhưng vì mỗi bước giám sát đều có loss riêng (L_CE + L_halt), gradient vẫn mang đầy đủ tín hiệu học. Thực nghiệm cho thấy detach **không giảm** hiệu năng so với full BPTT, mà **tiết kiệm** ~67% VRAM.

### Q6: "Dynamic Loss Scaling hoạt động thế nào?"
**A:** FP16 có khoảng biểu diễn hẹp — gradient nhỏ bị làm tròn về 0 (gradient underflow). Loss được nhân với S = 2¹⁶ trước backward, gradient tịnh tiến lên vùng an toàn. Trước optimizer step, chia lại cho S ở FP32. Nếu phát hiện Inf/NaN → S giảm một nửa.

### Q7: "GQA mang lại lợi ích gì cụ thể?"
**A:** Với n_h = 6, n_kv = 2: KV-Cache giảm **3 lần** → giải phóng memory bandwidth bottleneck → tăng tokens/second khi inference. Tổng FLOPs cho Attention giảm từ O(T·d² · 3 + T²·d) xuống O(T·d²·(1 + 2·n_kv/n_h) + T²·d).

---

> **Lưu ý cho người trình bày:**
> - Khi đọc **công thức**, hãy **chỉ tay vào slide** và đọc chậm, giải thích từng ký hiệu
> - Khi nói về **thuật toán**, hãy mô tả **từng dòng pseudocode**, không nhảy bước
> - Khi trình bày **kết quả**, hãy **so sánh trực tiếp** các con số, dùng cụm từ như "tăng X lần", "gấp Y lần tham số"
> - Giữ **tone tự nhiên**, không đọc nguyên văn script — script là guideline, hãy diễn đạt bằng lời của mình
> - Thời gian tổng: ~55-60 phút (không tính Q&A)
