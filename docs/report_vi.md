# DiffCSE: tái lập, thử trên dữ liệu mới và phân tích

**Đồ án môn CS221 (Xử lý ngôn ngữ tự nhiên).** Cập nhật ngày 03/12/2026.

**Bài báo:** Yung-Sung Chuang và cộng sự, *DiffCSE: Difference-based Contrastive Learning for Sentence Embeddings*, hội nghị NAACL 2022, trang 4207–4218.

**Báo cáo gồm ba phần:**
- **Phần A:** hiểu và trình bày lại bài báo. Bài toán là gì, trước đây người ta giải thế nào, còn thiếu gì, DiffCSE giải ra sao, kết quả chính. Phần này kèm kết quả nhóm kiểm lại.
- **Phần B:** thực nghiệm ngoài bài báo. Nhóm đem DiffCSE và SimCSE (phương pháp nền mà DiffCSE muốn vượt) đi thử trên 5 bộ dữ liệu bài báo không dùng.
- **Phần C:** phân tích vì sao kết quả khác nhau, kèm các ví dụ model làm sai.

> **Lưu ý về độ tin cậy.**
> - Mọi con số "của nhóm" đều được đo thật và lưu lại cùng file log.
> - Code đánh giá tiếng Việt và code phân tích ở Phần C đều đã được kiểm tra lại bằng một script tính lại độc lập (viết riêng, không dùng chung code với script gốc): mọi số đều khớp, không số nào phải sửa.

---

## Mục lục
- [0. Tóm tắt nhanh](#0-tóm-tắt-nhanh)
- [1. Các khái niệm cần biết để đọc báo cáo](#1-các-khái-niệm-cần-biết-để-đọc-báo-cáo)
- [Phần A: Hiểu và trình bày lại DiffCSE](#phần-a-hiểu-và-trình-bày-lại-diffcse)
- [Phần B: Thử DiffCSE và SimCSE trên 5 bộ dữ liệu mới](#phần-b-thử-diffcse-và-simcse-trên-5-bộ-dữ-liệu-mới)
- [Phần C: Phân tích vì sao](#phần-c-phân-tích-vì-sao)

---

## 0. Tóm tắt nhanh

**Bài toán.** Biến một câu thành một vector số. Hai câu cùng nghĩa phải cho hai vector gần nhau, và việc học phải làm được **mà không cần ai gán nhãn**.

**DiffCSE làm gì.** DiffCSE dựa trên SimCSE. SimCSE dạy model rằng hai bản "hơi nhiễu" của cùng một câu phải cho cùng một vector. DiffCSE giữ nguyên điều đó và thêm một bài tập phụ:
1. Thay ngẫu nhiên vài từ trong câu.
2. Một model thứ hai nhìn vector của câu gốc rồi đoán từ nào đã bị thay.

Muốn đoán đúng thì vector phải "nhớ" câu gốc thật chi tiết. Nhờ vậy vector nhạy hơn với những thay đổi nhỏ làm đổi nghĩa.

**Bài báo nói:** DiffCSE hơn SimCSE **2,24 điểm** trên bộ đo chuẩn (78,49 so với 76,25, trung bình 7 bộ STS).

**Nhóm làm được những gì:**

1. **Kiểm lại số của bài báo bằng model tác giả công bố.** Số khớp tới 0,01 điểm, tức cách đo của nhóm là chuẩn.
2. **Tự train lại từ đầu** theo đúng công thức (1 triệu câu Wikipedia):
   - DiffCSE của nhóm đạt 77,45 (bài báo 78,49).
   - SimCSE của nhóm đạt 77,98, cao hơn cả DiffCSE.
   - Nghĩa là **lần train của nhóm không lặp lại được lợi thế của DiffCSE.**
3. **Thử trên 5 bộ dữ liệu mới**, gồm văn bản y sinh, câu ngắn đời thường, bài báo dài, cặp câu "đổi chỗ từ" và tiếng Việt. Kết quả:
   - DiffCSE do tác giả công bố thường nhỉnh hơn SimCSE một chút.
   - DiffCSE do nhóm train thì không.
   - Ở các bộ khó nhất (đổi chỗ từ, bài báo dài, tiếng Việt), **cả hai cùng yếu như nhau**.
4. **Phân tích ra 5 lý do** khiến kết quả khác nhau:
   - **Model nhạy với từ bị thay, không nhạy với từ bị đổi chỗ:** DiffCSE chỉ được dạy phát hiện *từ bị thay*. Vì vậy nó giỏi hơn khi hai câu khác nhau ở vài từ, nhưng không giỏi hơn khi các từ bị *đổi chỗ* hoặc câu bị phủ định.
   - **Lợi thế phụ thuộc lần train:** lợi thế ~2 điểm chỉ thấy ở model tác giả công bố. Rất có thể nó phụ thuộc vào "may rủi" của lần train.
   - **Văn bản dài và thuật ngữ chuyên ngành:** model chỉ học câu ngắn (tối đa 32 từ con), nên gặp văn bản dài hay thuật ngữ y sinh thì đều yếu.
   - **Tiếng Việt:** tokenizer của model tiếng Anh **xóa dấu** (đòi, đói, đôi, đổi… đều thành "đoi"). Lỗi nằm ở đầu vào nên phương pháp train nào cũng không cứu được.
   - **Lỗi của dữ liệu đánh giá:** một số "lỗi" của model thực ra là lỗi của chính dữ liệu, như trang web thu thập hỏng, nhãn mâu thuẫn hay câu dịch sai.

---

## 1. Các khái niệm cần biết để đọc báo cáo

**Sentence embedding (vector câu).** Mỗi câu được biến thành một dãy 768 con số. Độ giống nhau giữa hai câu đo bằng **cosine** giữa hai vector, có giá trị từ −1 đến 1, càng gần 1 càng giống.

**BERT, RoBERTa.** Hai mô hình ngôn ngữ đã được huấn luyện sẵn trên rất nhiều văn bản tiếng Anh. DiffCSE và SimCSE không tạo model mới từ đầu: chúng lấy BERT hoặc RoBERTa rồi **tinh chỉnh thêm** để vector câu tốt hơn.

**STS (Semantic Textual Similarity).** Loại dữ liệu gồm các cặp câu được người chấm điểm giống nghĩa, ví dụ thang 0–5:
- "Một người đàn ông đang chơi guitar" và "Một người đàn ông chơi đàn guitar" → khoảng 5 điểm.
- "Một người đàn ông đang chơi guitar" và "Một người phụ nữ đang thái hành" → khoảng 0 điểm.

**Spearman (×100), cách chấm điểm trên STS.**
1. Model tính cosine cho từng cặp câu.
2. Xếp các cặp theo cosine, rồi xếp chúng theo điểm người chấm.
3. Spearman đo hai cách xếp này khớp nhau đến đâu: **100 là khớp hoàn toàn**, 0 là không liên quan.

Chỉ thứ tự là quan trọng. Model có thể cho mọi cặp cosine rất cao mà vẫn đạt điểm tốt, miễn là cặp giống hơn có cosine cao hơn.

**AP (Average Precision), cách chấm khi nhãn chỉ là "có/không".** Xếp các cặp theo cosine từ cao xuống thấp. AP cao nghĩa là các cặp "đúng là cùng nghĩa" nằm dồn ở đầu danh sách. Nếu xếp ngẫu nhiên, AP bằng tỉ lệ cặp "có" trong dữ liệu. Ví dụ ở bộ PAWS, mức đoán bừa là 44,2.

**Khoảng tin cậy 95%, viết là [a; b].**
- Bộ test chỉ là một mẫu nhỏ, đổi mẫu khác thì điểm sẽ xê dịch.
- Nhóm lấy mẫu lại các cặp câu 1.000 lần (gọi là bootstrap) và tính điểm mỗi lần.
- Khoảng [a; b] chứa 95% số điểm thu được.
- Bộ càng nhỏ thì khoảng càng rộng, kết luận càng kém chắc.

**So sánh ghép cặp, dấu ✱.**
- Để biết DiffCSE có hơn SimCSE thật không, mỗi lần lấy mẫu lại thì **dùng cùng một tập cặp câu cho cả hai model** rồi lấy hiệu điểm.
- Nếu khoảng tin cậy của hiệu nằm hẳn bên dương hoặc hẳn bên âm (không chứa 0), ta đánh dấu **✱**. Dấu này nghĩa là "khác nhau thật trên bộ dữ liệu này, không phải do may rủi chọn mẫu".
- **Ba giới hạn:**
  - **So nhiều lần:** nhóm so tất cả 52 lần, và 30 lần có dấu ✱. Khi so nhiều lần như vậy, vài dấu ✱ có thể xuất hiện do ngẫu nhiên. Nếu áp cách hiệu chỉnh nghiêm nhất (Bonferroni) thì còn 21/30 dấu ✱. Những chỗ mất dấu khi hiệu chỉnh được ghi rõ ở từng bảng là **"✱ yếu"**.
  - **Một bản mỗi model:** vì vậy ✱ nói "*bản* DiffCSE này hơn *bản* SimCSE kia", chưa chắc nói được "*phương pháp* DiffCSE hơn *phương pháp* SimCSE".
  - **Không đo độ dao động giữa các lần train:** bootstrap chỉ lấy mẫu lại các cặp câu test, không cho biết train lại lần khác thì điểm dao động bao nhiêu.

**"Bản công khai" và "bản nhóm".**
- **Bản công khai:** model do chính tác giả DiffCSE và SimCSE đưa lên mạng.
- **Bản nhóm:** model nhóm tự train lại từ đầu theo đúng công thức trong bài báo, cùng 1 triệu câu Wikipedia và cùng thiết lập, train một lần (seed 42).

Nhóm có 4 bản tự train: SimCSE-BERT, DiffCSE-BERT, SimCSE-RoBERTa, DiffCSE-RoBERTa.

**Dev và test.**
- Tập **dev** dùng để chọn model trong lúc train. Bài báo chọn theo STS-B dev, cứ 125 bước train thì đo một lần.
- Tập **test** chỉ dùng một lần để báo kết quả cuối.

**Token.** Mảnh từ mà model đọc. Một từ có thể bị cắt thành nhiều token. Lúc train, mỗi câu bị cắt còn tối đa **32 token**.

---

# Phần A: Hiểu và trình bày lại DiffCSE

## A1. Bài toán

| | |
|---|---|
| **Input** | Một câu, ví dụ: "A man is playing a guitar." |
| **Output** | Một vector 768 số, ký hiệu **h = f(x)**, với *f* là bộ mã hóa (encoder). |
| **Mục tiêu** | Câu cùng nghĩa → cosine cao. Câu khác nghĩa → cosine thấp. |
| **Điều kiện** | **Không giám sát:** chỉ có 1 triệu câu Wikipedia, không ai cho biết câu nào cùng nghĩa câu nào. |

**Vì sao bài toán quan trọng:**
- Tìm kiếm theo nghĩa (gõ câu hỏi, tìm đoạn văn có cùng ý).
- Gom nhóm văn bản, lọc tin trùng.
- Bước "tìm tài liệu liên quan" trong các hệ thống hỏi–đáp dùng mô hình lớn (RAG).

Tính cosine giữa hai vector có sẵn nhanh hơn rất nhiều so với cho một mô hình lớn đọc từng cặp câu.

**Vì sao "không giám sát" quan trọng:** dữ liệu có nhãn (người ngồi chấm từng cặp câu) đắt và hiếm, nhất là với ngôn ngữ ít tài nguyên. Trong khi đó, câu không nhãn thì có vô hạn.

## A2. Bài báo đo chất lượng thế nào

1. **7 bộ STS** gồm STS12, STS13, STS14, STS15, STS16, STS-Benchmark (STS-B) và SICK-R, đều là các cặp câu tiếng Anh ngắn, phần lớn lấy từ tin tức, chú thích ảnh và diễn đàn.
   - Chỉ tính cosine rồi đo Spearman, **không train gì thêm** trên các bộ này.
   - Điểm chính của bài báo là **trung bình 7 bộ**.
2. **7 bài toán phân loại "transfer"**: đoán cảm xúc bình luận phim (MR), đánh giá sản phẩm (CR), câu chủ quan hay khách quan (SUBJ), quan điểm (MPQA), cảm xúc câu (SST-2), loại câu hỏi (TREC), cặp câu diễn đạt lại (MRPC).
   - Giữ nguyên vector câu, chỉ train một bộ phân loại đơn giản ở trên, đo độ chính xác.
   - Cách đo này kiểm tra vector có "mang" đủ thông tin cho việc khác không.

## A3. Trước DiffCSE người ta giải thế nào

| Cách làm | Ý tưởng | Kết quả / hạn chế |
|---|---|---|
| Lấy trung bình vector các token của BERT | Không cần train gì | Chỉ đạt **56,70** điểm STS. Lý do: vector của BERT gốc dồn vào một vùng hẹp, nên hai câu bất kỳ cũng có cosine cao. |
| InferSent, Universal Sentence Encoder, Sentence-BERT | Train trên dữ liệu có nhãn, như cặp câu "kéo theo / mâu thuẫn" | Tốt, nhưng **cần nhãn người**. |
| Học tương phản (contrastive learning): ConSERT, DeCLUTR | Tạo hai "phiên bản" của cùng một câu (xóa từ, đổi chỗ từ, thay từ…), kéo hai vector của chúng lại gần, đẩy xa vector của các câu khác | Phải chọn cách biến đổi câu cho khéo. |
| **SimCSE** (Gao và cộng sự, 2021) | Cách biến đổi đơn giản nhất: đưa **cùng một câu** qua model hai lần. Mỗi lần model tắt ngẫu nhiên một số nơ-ron (dropout), nên ra hai vector hơi khác nhau, và hai vector đó là "cặp dương". | **76,25** điểm, tốt nhất thời điểm đó và rất đơn giản. |

**Cách SimCSE học (contrastive loss):**
- Trong một lô 64 câu, mỗi câu có hai vector dropout.
- Model phải nhận ra: trong 64 ứng viên, vector giống câu i nhất là bản dropout còn lại của chính câu i.
- Công thức:

  L_contrast = − log [ exp(cos(h_i, h_i⁺) / τ) / Σ_j exp(cos(h_i, h_j⁺) / τ) ],  τ = 0,05

## A4. Khoảng trống mà DiffCSE nhắm tới

Khi phát triển SimCSE, tác giả đã thử dùng những cách biến đổi "mạnh" hơn dropout. Ví dụ: **thay 15% số từ** bằng từ do một mô hình ngôn ngữ đoán. Kết quả là **điểm tụt mạnh**.

**Lý do:** thay từ có thể **đổi nghĩa câu**. "you can **do** it" thành "you can **use** it" đã là câu khác nghĩa. Nhưng SimCSE vẫn ép hai câu đó phải có vector giống nhau. Tức là **dạy model bỏ qua đúng những thay đổi làm đổi nghĩa**, ngược với điều ta muốn.

> **Nhóm kiểm chứng được hiện tượng này.** Nhóm train SimCSE và thêm các cặp dương kiểu "câu gốc ↔ câu bị thay 15% từ". Điểm trên STS-B dev:
>
> | Cách train | Bài báo | Nhóm |
> |---|---:|---:|
> | SimCSE thường (chỉ dropout) | 81,47 | 82,20 |
> | SimCSE + cặp "thay 15% từ" | 73,59 | 72,01 |
>
> Cả bài báo và nhóm đều tụt khoảng 8–10 điểm.

**Khoảng trống:** trước DiffCSE chỉ có hai lựa chọn: dùng kiểu biến đổi "có hại" này (và bị hại), hoặc bỏ nó đi. Chưa ai **tận dụng** được thông tin nằm trong nó.

## A5. Ý tưởng của DiffCSE: "bất biến" với cái này, "nhạy" với cái kia

Ý tưởng mượn từ thị giác máy tính (Dangovski và cộng sự, 2021). Với ảnh một con mèo:
- **Chuyển sang ảnh xám:** vẫn là con mèo đó, nên vector nên **giữ nguyên** (bất biến).
- **Xoay ảnh 90°:** vẫn là mèo, nhưng model nên **biết** ảnh đã bị xoay, nên vector nên **thay đổi theo** (gọi là *equivariance*, đồng biến).

Viết bằng ký hiệu: f(T(x)) = T′(f(x)). Nghĩa là biến đổi T trên đầu vào ứng với một biến đổi T′ trên vector. "Bất biến" chỉ là trường hợp đặc biệt khi T′ là "không làm gì".

**DiffCSE áp vào câu như sau:**

| Kiểu biến đổi câu | Có đổi nghĩa không? | DiffCSE muốn vector… | Làm bằng cách |
|---|---|---|---|
| Dropout | Không | **Giữ nguyên** | Giữ nguyên loss của SimCSE |
| Thay vài từ | Có thể | **Biết** câu đã bị thay ở đâu | Thêm bài tập "đoán từ bị thay" (A6) |

## A6. Phương pháp chi tiết

```
Câu gốc x ─────► Encoder f (BERT) ─────► vector h ─────────────────────┐
   │                                                                   │
   │ (1) che ngẫu nhiên 30% số từ                                       │ h được đưa vào
   ▼                                                                   ▼
  x′ ─► (2) Generator G (DistilBERT, KHÔNG train) điền lại ─► x″ ─► (3) Discriminator D (một BERT khác)
                                                                       với MỖI từ của x″, đoán:
                                                                       giữ nguyên (0) hay bị thay (1)?
```

**Ví dụ trong bài báo:**

| Bước | Câu |
|---|---|
| Câu gốc x | "You never know what you're gonna get." |
| Che 30% từ (x′) | "You [MASK] know what you're gonna [MASK]." |
| Generator điền lại (x″) | "You **gotta** know what you're gonna **do**." |
| Đáp án cho discriminator | 0 **1** 0 0 0 0 **1** (chỉ những từ khác câu gốc mới là 1) |

**Hai loss được cộng lại:**
- **L_contrast:** giống hệt SimCSE, giữ cho hai bản dropout của cùng một câu có vector giống nhau.
- **L_RTD** (Replaced Token Detection, "phát hiện từ bị thay"): discriminator đoán 0/1 cho từng từ. Điểm khác ELECTRA (phương pháp gốc của bài tập này) là discriminator **được nhìn thấy vector h của câu gốc**.
- **Tổng: L = L_contrast + λ · L_RTD**, với **λ = 0,005**. λ nhỏ như vậy vì L_RTD lớn hơn L_contrast khoảng 100–1000 lần, cần thu nhỏ để hai phần cân bằng.

**Vì sao cách này làm vector tốt hơn?**
- Discriminator chỉ đoán đúng nếu h chứa đủ chi tiết của câu gốc, để "so" với x″ và thấy chỗ khác (phép "diff", nên mới có tên Diff-CSE).
- Khi train, sai số của discriminator được truyền ngược **qua h về encoder**.
- Vì vậy encoder bị buộc phải tạo ra h nhạy với những từ quyết định nghĩa.

**Các thiết lập khác (nhóm dùng y hệt khi tự train):**
- **Encoder:** BERT-base hoặc RoBERTa-base. Phía trên vector câu có thêm một lớp MLP với BatchNorm (chuẩn hóa theo lô); lớp này chỉ dùng lúc train.
- **Generator:** DistilBERT (bản thu nhỏ của BERT), giữ cố định, không train.
- **Discriminator:** cùng kiến trúc với encoder.
- **Dữ liệu và siêu tham số:** 1 triệu câu Wikipedia tiếng Anh, 2 lượt qua dữ liệu, lô 64 câu, tốc độ học 7×10⁻⁶, câu cắt còn 32 token.
- **Lúc dùng:** bỏ generator, discriminator và MLP, chỉ giữ encoder. Vì vậy model lúc dùng **to bằng SimCSE**, còn lúc train thì gần gấp đôi.

## A7. Kết quả chính và kết quả nhóm kiểm lại

### A7.1 Đo lại model do tác giả công bố: khớp bài báo

Nhóm tải đúng các model tác giả đưa lên mạng, chạy đúng code đánh giá của họ, rồi so với số trong bài báo. Bảng dưới là điểm STS trung bình 7 bộ:

| Model | Bài báo | Nhóm đo lại |
|---|---:|---:|
| BERT lấy trung bình token (không train) | 56,70 | 56,70 |
| SimCSE-BERT | 76,25 | 76,25 |
| **DiffCSE-BERT** | **78,49** | **78,49** |
| SimCSE-RoBERTa | 76,57 | 76,56 |
| **DiffCSE-RoBERTa** | **78,21** | **78,21** |

**Đọc bảng:**
- Mọi số khớp tới 0,01 điểm. Với các bài toán transfer cũng vậy: DiffCSE-BERT 86,86 và DiffCSE-RoBERTa 87,04, đúng bằng bài báo.
- Như vậy **cách đo, dữ liệu đánh giá và môi trường chạy của nhóm đều đúng**. Mọi khác biệt về sau (nếu có) không phải do đo sai.
- Ở bản công khai, DiffCSE hơn SimCSE khoảng **2,2 điểm** với BERT và **1,6 điểm** với RoBERTa, đúng như bài báo nói.

### A7.2 Tự train lại từ đầu: không lặp lại được lợi thế của DiffCSE

Nhóm train cả 4 model trên đúng 1 triệu câu, đúng thiết lập của bài báo, mỗi model một lần:

| Model nhóm tự train | STS trung bình (nhóm) | Số bài báo | Chênh |
|---|---:|---:|---:|
| SimCSE-BERT | **77,98** | 76,16 | +1,82 |
| DiffCSE-BERT | 77,45 | 78,49 | −1,04 |
| SimCSE-RoBERTa | **76,90** | 76,41 | +0,49 |
| DiffCSE-RoBERTa | 75,97 | 78,21 | −2,24 |

(Hàng SimCSE ở cột "bài báo" là số SimCSE do chính tác giả DiffCSE train lại.)

**Đọc bảng:**
- **Kết quả quan trọng nhất của phần tái lập:** ở lần train của nhóm, **SimCSE nhỉnh hơn DiffCSE** với cả BERT (77,98 so với 77,45) lẫn RoBERTa (76,90 so với 75,97). Bài báo nói ngược lại.
- DiffCSE của nhóm thấp hơn bài báo 1–2 điểm, còn SimCSE của nhóm lại cao hơn bài báo. Hai chiều lệch này cộng lại làm mất khoảng cách 2,24 điểm.
- Nhóm **không train lại nhiều lần để cố đuổi theo số bài báo** (làm vậy là chọn kết quả cho đẹp). Cả hai số đều được báo cáo trung thực. Nguyên nhân có thể có nằm ở mục C7.

Với các bài toán transfer, model DiffCSE nhóm train theo "cấu hình transfer" của bài báo đạt **86,71**, so với 86,86 của bài báo, tức là khớp.

### A7.3 Các thí nghiệm "bỏ bớt / thay đổi một thành phần" (ablation)

Bài báo thay đổi từng thành phần một để xem thành phần nào quan trọng. Nhóm chạy lại phần lớn các thí nghiệm này, mỗi cấu hình train một lần. Điểm là STS-B dev, cao hơn là tốt hơn.

**(a) Hệ số λ (độ nặng của bài tập "đoán từ bị thay"):**

| λ | 0 (= SimCSE) | 0,0001 | 0,0005 | 0,001 | **0,005** (mặc định) | 0,01 | 0,05 | 0,1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bài báo | 82,22 | 83,90 | 84,40 | 84,24 | **84,56** | 83,44 | 84,11 | 83,66 |
| Nhóm | 84,14 | 84,07 | 82,26 | 84,42 | 83,69 | 82,49 | 82,86 | 81,95 |

**Đọc bảng:**
- **Bài báo:** λ = 0,005 tốt nhất, và mọi λ > 0 đều hơn λ = 0 (tức SimCSE). Đó là bằng chứng bài tập phụ có ích.
- **Nhóm:** không thấy đỉnh ở 0,005. λ = 0, tức không có bài tập phụ, đã đạt 84,14, ngang mức tốt nhất. Các mức λ khác dao động lên xuống 1–2 điểm không theo quy luật.
- **Diễn giải:** với một lần train mỗi cấu hình, dao động 1–2 điểm có thể chỉ là nhiễu. Vì vậy **nhóm không xác nhận được** rằng bài tập phụ giúp tăng điểm.

**(b) Tỉ lệ từ bị che:**

| Tỉ lệ che | 15% | 20% | 25% | **30%** (mặc định) | 40% | 50% |
|---|---:|---:|---:|---:|---:|---:|
| Bài báo | 84,48 | 84,04 | 84,49 | **84,56** | 84,48 | 83,91 |
| Nhóm | 84,21 | 82,39 | 82,49 | 83,69 | 83,38 | 83,93 |

**Đọc bảng:** bài báo thấy các mức gần như ngang nhau (chênh dưới 0,7 điểm), 30% nhỉnh nhất. Ở nhóm, 15% cao nhất, nhưng các mức cũng chỉ chênh khoảng 1,8 điểm. **Kết luận chung của cả hai: tỉ lệ che không quá quan trọng.**

**(c) BatchNorm trong lớp MLP:**

| | Có BatchNorm | Không BatchNorm | BatchNorm giúp thêm |
|---|---:|---:|---:|
| DiffCSE, bài báo | 84,56 | 83,23 | +1,33 |
| DiffCSE, nhóm | 83,69 | 82,53 | +1,16 |
| SimCSE, bài báo | 82,22 | 81,47 | +0,75 |
| SimCSE, nhóm | 84,14 | 82,20 | +1,94 |

**Đọc bảng:**
- Đây là thí nghiệm nhóm **tái lập rõ nhất**: BatchNorm giúp cả hai phương pháp, cùng chiều với bài báo, và mức độ gần giống nhau ở DiffCSE.
- Nó cũng giải thích một phần vì sao SimCSE của nhóm mạnh: nhóm train SimCSE **có** BatchNorm, nên được cộng thêm khoảng 2 điểm.

**(d) Bỏ hẳn phần contrastive, chỉ giữ bài tập "đoán từ bị thay":**

| | Bài báo | Nhóm |
|---|---:|---:|
| DiffCSE đầy đủ | 84,56 | 83,69 |
| Bỏ phần contrastive | 54,48 | 30,91 |

**Đọc bảng:**
- Cả hai đều cho thấy **phần contrastive (SimCSE) là xương sống**: bỏ nó đi thì điểm sụp. Bài tập "đoán từ bị thay" chỉ là phần phụ trợ.
- Nhóm sụp mạnh hơn nhiều. Lý do có thể: nhóm vẫn giữ λ = 0,005 khi bỏ phần contrastive, mà bài báo không nói rõ có giữ hay không. Với λ nhỏ như vậy, tín hiệu học truyền về encoder rất yếu.

**(e) Kích cỡ của generator (model điền từ):**

| Generator | BERT-large | BERT-base | BERT-medium | BERT-small | BERT-mini | DistilBERT (mặc định) |
|---|---:|---:|---:|---:|---:|---:|
| Bài báo | 82,93 | 83,63 | 82,25 | 82,64 | 82,12 | 84,56 |
| Nhóm | 83,54 | 82,80 | 82,94 | 83,36 | 84,25 | 83,69 |

**Đọc bảng:**
- Bài báo kết luận generator "vừa phải" (DistilBERT) là tốt nhất: generator quá mạnh thì từ thay vào quá khó phát hiện, quá yếu thì quá dễ.
- Ở nhóm, các kích cỡ chênh nhau dưới 1,5 điểm và không theo quy luật. Generator nhỏ (BERT-mini) còn cao nhất. **Nhóm không xác nhận được kết luận này.**

### A7.4 Phân tích không gian vector

**Tìm câu cùng nghĩa (retrieval).**
- **Cách đo:** trong 2.758 câu của STS-B test có 97 cặp được chấm 5/5 (cùng nghĩa hoàn toàn). Lấy **lần lượt cả hai câu** của mỗi cặp làm truy vấn (tổng 194 truy vấn), tìm trong toàn bộ 2.758 câu, xem câu kia có nằm ở vị trí số 1 không (recall@1).
- **Kết quả:**

| Model | Recall@1 |
|---|---:|
| Bài báo: SimCSE | 77,84 |
| Bài báo: DiffCSE | 78,87 |
| Nhóm: SimCSE | 77,84 |
| Nhóm: DiffCSE | 78,87 |
| DiffCSE bản công khai, nhóm đo | 79,90 |

- **Đọc kết quả:** ở bài toán tìm kiếm, DiffCSE nhỉnh hơn SimCSE khoảng 1 điểm, cả ở bài báo lẫn ở model nhóm tự train. Đây là một trong số ít chỗ lần train của nhóm cũng cho DiffCSE thắng.

**Alignment và uniformity** (hai chỉ số đo hình dạng không gian vector, cả hai **càng nhỏ càng tốt**):
- **Alignment:** các cặp câu cùng nghĩa có vector sát nhau đến đâu.
- **Uniformity:** các vector có trải đều trong không gian không, hay dồn một chỗ.

| Model | Alignment | Uniformity |
|---|---:|---:|
| Bài báo: SimCSE | 0,177 | −2,313 |
| Bài báo: DiffCSE | 0,097 | −1,438 |
| DiffCSE bản công khai, nhóm đo | 0,097 | −1,459 |
| Nhóm: SimCSE | 0,106 | −1,501 |
| Nhóm: DiffCSE | 0,093 | −1,389 |

**Đọc bảng:**
- Theo bài báo, DiffCSE thắng nhờ **alignment** (cặp cùng nghĩa sát nhau hơn) nhưng thua về **uniformity** (vector dồn lại, kém trải đều).
- Model nhóm cho **cùng chiều**: DiffCSE có alignment tốt hơn và uniformity kém hơn SimCSE.
- Hệ quả dễ thấy: với DiffCSE, **gần như mọi cặp câu đều có cosine rất cao**. Bài báo gọi đây là không gian bị "ép" (squeeze). Phần C4 cho thấy điều này gây hại ra sao.

## A8. Ưu điểm và nhược điểm của DiffCSE

**Ưu điểm**
- Ý tưởng gọn: chỉ thêm một bài tập phụ, không cần nhãn, model lúc dùng không to hơn SimCSE.
- Biến kiểu biến đổi "có hại" (thay từ) thành tín hiệu học có ích.
- Model tác giả công bố tốt hơn SimCSE trên bộ đo chuẩn (+2,24 điểm STS, +1 điểm transfer, +1 điểm tìm kiếm).
- Code và model công khai. Phần đánh giá tái lập rất dễ (nhóm khớp tới 0,01).

**Nhược điểm**
- **Train tốn hơn:** thêm generator và discriminator nên bộ nhớ và thời gian gần gấp đôi SimCSE.
- **Lợi thế mỏng và khó lặp lại:** nhóm train lại theo đúng công thức nhưng không thấy DiffCSE hơn SimCSE. Ablation của nhóm dao động 1–2 điểm, ngang với lợi thế mà bài báo báo cáo.
- **Không gian vector bị ép:** cosine của mọi cặp đều cao, nên khó phân biệt các cặp "gần giống" với nhau (mục C4).
- **Chỉ nhạy với kiểu thay đổi đã được dạy:** generator chỉ *thay từ tại chỗ*. Model không học được *đổi chỗ từ*, *đổi vai* ("chó chở người" và "người chở chó") hay *phủ định kép*. Chính bài báo cũng đưa ví dụ thất bại với phủ định kép.
- Chỉ học trên câu tiếng Anh ngắn (≤ 32 token), nên không có lợi thế với văn bản dài hay ngôn ngữ khác (Phần B).
- Chưa thử thiết lập có giám sát.

---

# Phần B: Thử DiffCSE và SimCSE trên 5 bộ dữ liệu mới

## B1. Làm gì, vì sao, làm thế nào

**Làm gì.** Bài báo chỉ đánh giá trên 7 bộ STS "kinh điển": câu ngắn, tiếng Anh, chủ đề phổ thông. Nhóm đem **các model đã có** (không train thêm) đi thử trên 5 bộ dữ liệu bài báo chưa dùng.

**Vì sao.** Để trả lời câu hỏi: *"DiffCSE hơn SimCSE thì hơn ở loại dữ liệu nào, và còn hơn không khi dữ liệu khác đi?"* Mỗi bộ được chọn để thay đổi đúng **một** yếu tố:

| Bộ dữ liệu | Thay đổi yếu tố gì so với dữ liệu của bài báo |
|---|---|
| BIOSSES | **Chủ đề**: văn bản khoa học y sinh, đầy thuật ngữ |
| STS17 | **Gần như không đổi**: cùng loại câu ngắn đời thường, chỉ là bộ mới |
| STS22 | **Độ dài**: bài báo hàng trăm từ thay vì một câu |
| PAWS | **Kiểu khó**: hai câu cùng bộ từ, chỉ đổi chỗ, nhưng có thể khác nghĩa |
| ViSTS | **Ngôn ngữ**: chính các bộ STS của bài báo, dịch sang tiếng Việt |

**Làm thế nào.**
- **8 model**, so từng cặp DiffCSE với SimCSE:
  - Bản công khai và bản nhóm tự train.
  - Mỗi loại có BERT và RoBERTa.
- **Cách lấy vector và đo:** vector câu lấy giống hệt bài báo. Tính cosine cho từng cặp rồi chấm bằng Spearman (với PAWS dùng AP), kèm khoảng tin cậy 95%.
- **Kiểm tra code đánh giá trước khi tin số:**
  - Nhóm chạy chính code mới trên STS-B test (bộ mà công cụ chuẩn của bài báo đã cho số). Kết quả lệch nhỏ hơn 0,002 điểm.
  - Phần tiếng Việt được kiểm tra lại bằng một script tính lại độc lập: toàn bộ số đều khớp.

**Cách đọc các bảng trong phần này:** mỗi bảng có 4 dòng (4 cặp model). Hai cột đầu là điểm của SimCSE và DiffCSE. Cột cuối là **hiệu DiffCSE − SimCSE**, kèm khoảng tin cậy và dấu ✱ nếu khác biệt là thật (xem mục 1).

## B2. Từng bộ dữ liệu

### B2.1 BIOSSES: câu trong văn bản y sinh

**Là gì.** 100 cặp câu lấy từ các bài báo khoa học y sinh (cuộc thi TAC 2014 Biomedical Summarization). 5 chuyên gia y sinh chấm mức giống nghĩa từ 0 đến 4 (Soğancıoğlu và cộng sự, 2017).
Ví dụ một cặp được chấm 4/4:
- "It has recently been shown that Craf is essential for **Kras G12D-induced NSCLC**."
- "It has recently become evident that Craf is essential for the onset of **Kras-driven non-small cell lung cancer**."

**Task.** Đo độ giống nghĩa câu (STS), chấm bằng Spearman.

**Vì sao chọn.** Thử xem model học trên Wikipedia phổ thông có hiểu được **thuật ngữ chuyên ngành** và từ viết tắt không. Câu ở đây cũng dài hơn câu trong STS thông thường.

| Cặp model | SimCSE | DiffCSE | DiffCSE − SimCSE |
|---|---:|---:|---|
| BERT, bản công khai | 70,68 | 75,83 | +5,15 [−2,07; +11,78] |
| BERT, bản nhóm | 73,98 | 75,11 | +1,13 [−1,45; +3,46] |
| RoBERTa, bản công khai | 67,71 | 66,15 | −1,56 [−7,45; +3,92] |
| RoBERTa, bản nhóm | 71,86 | 66,95 | −4,91 [−10,55; +0,91] |

**Kết quả nói gì.**
- **So với bộ chuẩn:** điểm khoảng 66–76, thấp hơn các bộ STS chuẩn (khoảng 76–82). Văn bản chuyên ngành khó hơn với mọi model.
- **DiffCSE so với SimCSE:**
  - Với BERT, DiffCSE cao hơn (+5 điểm ở bản công khai, +1 ở bản nhóm).
  - Với RoBERTa, DiffCSE lại thấp hơn (−1,6 và −4,9).
  - Nhưng **mọi khoảng tin cậy đều chứa 0**. 100 cặp câu là quá ít: chỉ cần vài cặp khác đi là thứ hạng đảo. Kết luận đúng là **không phân định được ai hơn trên bộ này**.
- **BERT hay RoBERTa:** với cả hai phương pháp, BERT hơn RoBERTa vài điểm. Phương pháp train không quyết định nhiều bằng model nền ở đây.

**Vì sao.** Cả hai phương pháp dùng cùng dữ liệu train (Wikipedia phổ thông), nên cùng thiếu kiến thức y sinh. Mục C6 cho thấy các lỗi nặng nhất là do model không biết "NSCLC" chính là "non-small cell lung cancer".

### B2.2 STS17: câu ngắn đời thường (bộ mới cùng loại)

**Là gì.** Phần tiếng Anh–tiếng Anh của cuộc thi SemEval-2017 (Cer và cộng sự, 2017). Gồm 250 cặp câu ngắn mô tả cảnh hoặc hành động, chấm 0–5.
Ví dụ một cặp được chấm 1,8/5:
- "A man is carrying a canoe with a dog."
- "A dog is carrying a man in a canoe."

**Task.** Đo độ giống nghĩa câu (STS), chấm bằng Spearman.

**Vì sao chọn.** Dữ liệu cùng kiểu với 7 bộ của bài báo nhưng bài báo **không dùng**. Đây là phép thử "lợi thế có mang sang bộ mới không", khi hầu như không thay đổi yếu tố nào.

| Cặp model | SimCSE | DiffCSE | DiffCSE − SimCSE |
|---|---:|---:|---|
| BERT, bản công khai | 83,90 | 86,26 | **+2,36 [+0,23; +4,75] ✱ yếu** |
| BERT, bản nhóm | 86,01 | 85,48 | −0,52 [−2,00; +1,05] |
| RoBERTa, bản công khai | 81,82 | 82,21 | +0,40 [−1,88; +2,92] |
| RoBERTa, bản nhóm | 81,70 | 82,59 | +0,89 [−1,63; +3,63] |

**Kết quả nói gì.**
- **Điểm số:** mọi model đều đạt điểm cao (82–86), vì đây đúng là "sân nhà": câu ngắn, chủ đề phổ thông.
- **Bản công khai, BERT:** DiffCSE hơn SimCSE **+2,36 điểm**. Mức này gần bằng lợi thế bài báo báo cáo trên bộ chuẩn, nên model tác giả công bố **có vẻ mang được lợi thế sang bộ mới cùng loại**. Tuy nhiên đây là "✱ yếu": khoảng tin cậy chỉ vừa đủ không chạm 0 (+0,23), và nếu hiệu chỉnh cho việc so nhiều lần thì không còn chắc chắn. Với chỉ 250 cặp câu, nên coi đây là dấu hiệu chứ chưa phải bằng chứng.
- **Bản nhóm:** DiffCSE và SimCSE ngang nhau (chênh dưới 1 điểm, không ✱), giống như kết quả trên bộ chuẩn ở A7.2.
- **RoBERTa:** chênh lệch nhỏ và không chắc chắn.

**Vì sao.** Khi dữ liệu giống dữ liệu gốc, model nào tốt trên bộ chuẩn thì tốt trên bộ mới. Phương pháp không quyết định trực tiếp: khoảng cách giữa hai bản công khai và giữa hai bản nhóm khác nhau, dù phương pháp giống hệt (xem C1).

### B2.3 STS22: độ giống nhau của hai **bài báo dài**

**Là gì.** Cuộc thi SemEval-2022 Task 8, *so sánh bài báo tin tức đa ngôn ngữ*. Mỗi cặp là **hai bài báo**, người đọc chấm mức giống nhau 1–4 (nhóm dùng phần tiếng Anh, 197 cặp).

**Độ dài.**
- Bài dài hơn trong mỗi cặp có trung vị **591 token**, trong khi lúc train model chỉ thấy câu ≤ 32 token.
- **Không cặp nào** ngắn hơn 32 token.
- 112/197 cặp có ít nhất một bài dài hơn 512 token. 512 là giới hạn của BERT, nên phần thừa bị cắt bỏ.

**Task.** Đo độ giống nghĩa ở mức văn bản, chấm bằng Spearman.

**Vì sao chọn.** Thử xem model có "tóm" được ý của **cả một văn bản dài** vào một vector không. Đây là việc chúng chưa từng được dạy.

| Cặp model | SimCSE | DiffCSE | DiffCSE − SimCSE |
|---|---:|---:|---|
| BERT, bản công khai | 59,74 | 61,84 | +2,10 [−0,03; +4,25] |
| BERT, bản nhóm | 61,87 | 61,34 | −0,53 [−2,22; +0,90] |
| RoBERTa, bản công khai | 60,21 | 60,78 | +0,57 [−1,30; +2,70] |
| RoBERTa, bản nhóm | 61,21 | 60,45 | −0,76 [−2,21; +0,85] |

**Kết quả nói gì.**
- **Mọi model đều tụt mạnh**, từ khoảng 80 trên STS-B xuống còn khoảng 60. Văn bản dài là điểm yếu chung.
- **8 model gần như bằng nhau** (59,7–61,9). Không khác biệt nào là chắc chắn (không ✱). Bản công khai BERT nhỉnh +2,10 nhưng khoảng tin cậy chạm 0.
- Văn bản dài làm khó **mọi** model **như nhau**, nên bộ này không giúp phân biệt hai phương pháp.

**Vì sao.** Cả hai phương pháp chỉ khác nhau ở bài tập phụ "đoán từ bị thay". Bài tập này giúp nhận ra *một từ khác* trong *một câu ngắn*, không giúp tóm ý cả văn bản. Mục C3 phân tích sâu hơn theo độ dài. Mục C6 cho thấy nhiều lỗi nặng nhất ở bộ này thực ra là **lỗi của dữ liệu**, do trang web thu thập bị hỏng.

### B2.4 PAWS: hai câu cùng bộ từ, chỉ **đổi chỗ**

**Là gì.** *Paraphrase Adversaries from Word Scrambling* (Zhang và cộng sự, 2019). 8.000 cặp câu Wikipedia trong tập test. Mỗi cặp được tạo bằng cách **đổi chỗ các từ** của một câu (rồi dịch đi dịch lại), nên hai câu gần như **dùng cùng một bộ từ**. Mỗi cặp có nhãn 1 (cùng nghĩa, tức diễn đạt lại) hoặc 0 (khác nghĩa). 44,2% cặp có nhãn 1.
Ví dụ một cặp **khác nghĩa** (nhãn 0):
- "The river **Suceava** is a tributary of the River **Ascunsu** in Romania."
- "The river **Ascunsu** is a tributary of the River **Suceava** in Romania."

Hai câu dùng đúng cùng các từ nhưng nghĩa ngược nhau: sông nào đổ vào sông nào.

**Task.** Phân loại cặp câu: cùng nghĩa hay không. Không train bộ phân loại, chỉ xếp theo cosine và chấm bằng AP. **Mức đoán bừa = 44,2.**

**Vì sao chọn.** DiffCSE tự nhận là nhạy với những **khác biệt nhỏ làm đổi nghĩa**. PAWS chính là bộ đề toàn những khác biệt như vậy, nên là **phép thử trực tiếp nhất** cho lời hứa của DiffCSE.

| Cặp model | SimCSE (AP) | DiffCSE (AP) | DiffCSE − SimCSE |
|---|---:|---:|---|
| BERT, bản công khai | 52,52 | 50,84 | **−1,68 ✱** |
| BERT, bản nhóm | 48,40 | 49,28 | **+0,88 ✱** |
| RoBERTa, bản công khai | 48,22 | 49,20 | **+0,98 ✱** |
| RoBERTa, bản nhóm | 50,21 | 46,49 | **−3,72 ✱** |

**Kết quả nói gì.**
- **Đây là kết quả bất ngờ nhất.** Mọi model chỉ hơn mức đoán bừa (44,2) từ **2 đến 8 điểm**. Thực tế là **không model nào làm được bài này**.
- **Về dấu ✱:** mọi hiệu số đều được đánh dấu "khác biệt thật", vì 8.000 cặp là rất nhiều. Nhưng các hiệu này rất nhỏ (1–4 điểm) và **đổi chiều lung tung**: hai cặp DiffCSE thắng, hai cặp DiffCSE thua. "Khác biệt thật" ở đây chỉ có nghĩa là hai model khác nhau đôi chút, không có nghĩa là phương pháp nào giỏi hơn.
- **Lời hứa của DiffCSE không đúng ở đây:** nó **không** phân biệt tốt hơn SimCSE trên chính loại dữ liệu nó tuyên bố mạnh.

**Vì sao.** Mục C4 giải thích chi tiết. Tóm gọn:
1. DiffCSE được dạy phát hiện từ bị **thay**, còn PAWS là từ bị **đổi chỗ**. Hai việc này khác nhau.
2. Không gian vector của DiffCSE bị "ép", nên mọi cặp đều có cosine khoảng 0,99.

### B2.5 ViSTS: câu **tiếng Việt**

**Là gì.** Bản dịch tiếng Việt của **chính 7 bộ STS** mà bài báo dùng (STS12–16, STS-B, SICK-R), bộ dữ liệu `anti-ai/ViSTS`. Tổng cộng khoảng 23.850 cặp. Bộ SICK-R ở đây là toàn bộ 9.927 cặp, nhiều hơn bản tiếng Anh mà bài báo dùng, nên không so trực tiếp được với SICK-R tiếng Anh.
Ví dụ một cặp được chấm 5/5:
- "Một con chó nâu đang chạy qua bụi rậm"
- "Một con chó, màu nâu, đang chạy qua bụi cây"

**Task.** Đo độ giống nghĩa câu (STS), chấm bằng Spearman, báo trung bình 7 bộ.

**Vì sao chọn.** Nội dung y hệt bộ đo của bài báo, **chỉ đổi ngôn ngữ**, nên mọi khác biệt là do ngôn ngữ. Các model đều chỉ học tiếng Anh, nên đây là phép thử "dùng thẳng sang ngôn ngữ khác, không học thêm".

| Cặp model | SimCSE | DiffCSE | DiffCSE − SimCSE |
|---|---:|---:|---|
| BERT, bản công khai | 52,88 | 53,56 | **+0,68 [+0,21; +1,11] ✱ yếu** |
| BERT, bản nhóm | 52,95 | 51,37 | **−1,58 [−1,83; −1,32] ✱** |
| RoBERTa, bản công khai | 49,21 | 51,03 | **+1,82 [+1,37; +2,26] ✱** |
| RoBERTa, bản nhóm | 48,39 | 49,88 | **+1,50 [+0,91; +2,05] ✱** |

Hai mốc để so sánh, dùng mBERT: một BERT **đa ngôn ngữ** (biết cả tiếng Việt) nhưng **chưa được tinh chỉnh** cho vector câu:

| Mốc | Điểm |
|---|---:|
| mBERT chưa tinh chỉnh, vector = trung bình các token | **57,21** |
| mBERT chưa tinh chỉnh, vector = token [CLS] (cách lấy giống SimCSE/DiffCSE) | 33,34 |

**Kết quả nói gì.**
- **Model tiếng Anh tụt mạnh:** chỉ còn **khoảng 48–54** điểm, so với khoảng 76–80 trên đúng các bộ này bằng tiếng Anh. Mất khoảng 25–30 điểm chỉ vì đổi ngôn ngữ.
- **Model chưa học gì nhưng biết tiếng Việt lại thắng:** mBERT chưa tinh chỉnh đạt 57,21, **cao hơn mọi model** SimCSE/DiffCSE. "Biết ngôn ngữ" quan trọng hơn "được dạy làm vector câu".
- **Cách lấy vector quan trọng không kém:** cùng mBERT đó, lấy vector [CLS] thì chỉ được 33,34.
- **DiffCSE so với SimCSE:** khác biệt nhỏ (dưới 2 điểm), dù đều có ✱ (vì có hơn 23.000 cặp). Với RoBERTa, DiffCSE nhỉnh hơn ở cả hai bản. Với BERT, bản công khai DiffCSE nhỉnh hơn còn bản nhóm thì thua. Không có quy luật chung cho "phương pháp".

**Vì sao.** Mục C5 cho thấy nguyên nhân chính nằm ở **cách model cắt chữ (tokenizer)**:
- BERT tiếng Anh **xóa hết dấu tiếng Việt**.
- RoBERTa thì **băm mỗi từ thành 3–4 mảnh**.

Khi đầu vào đã hỏng như vậy, bài tập phụ của DiffCSE không bù lại được.

## B3. Tổng hợp: DiffCSE có hơn SimCSE không?

Hiệu DiffCSE − SimCSE trên từng bộ. **Dương** nghĩa là DiffCSE tốt hơn. ✱ nghĩa là khác biệt thật.

| Bộ dữ liệu | BERT công khai | BERT nhóm | RoBERTa công khai | RoBERTa nhóm |
|---|---|---|---|---|
| STS-B test (bộ chuẩn của bài báo) | **+3,74 ✱** | −0,35 | **+2,16 ✱** | **−1,34 ✱ yếu** |
| BIOSSES (y sinh) | +5,15 | +1,13 | −1,56 | −4,91 |
| STS17 (câu đời thường) | **+2,36 ✱ yếu** | −0,52 | +0,40 | +0,89 |
| STS22 (bài báo dài) | +2,10 | −0,53 | +0,57 | −0,76 |
| PAWS (đổi chỗ từ, AP) | **−1,68 ✱** | **+0,88 ✱** | **+0,98 ✱** | **−3,72 ✱** |
| ViSTS (tiếng Việt, tb 7 bộ) | **+0,68 ✱ yếu** | **−1,58 ✱** | **+1,82 ✱** | **+1,50 ✱** |

"✱ yếu" là chỗ có ✱ nhưng mất dấu nếu hiệu chỉnh nghiêm cho việc so nhiều lần (xem mục 1). Lưu ý thêm: ViSTS STS-B là bản dịch của chính STS-B test, nên hai hàng này không hoàn toàn độc lập với nhau.

**Ba điều rút ra:**
1. **Theo cột:**
   - Cột "BERT công khai" gần như toàn dương: model DiffCSE tác giả công bố thường hơn SimCSE công bố, ở cả bộ cũ lẫn bộ mới.
   - Cột "BERT nhóm" gần như toàn âm hoặc bằng 0: model nhóm train theo đúng công thức thì không hơn.
   - Phương pháp giống hệt nhau, chỉ khác lần train, mà kết luận đổi ngược. Vì vậy **lợi thế gắn với từng model cụ thể nhiều hơn là với phương pháp** (C1).
2. **Theo hàng:** DiffCSE hơn rõ nhất trên **câu ngắn đời thường** (STS-B, STS17), đúng loại dữ liệu nó được thiết kế cho. Trên bài báo dài, văn bản y sinh và câu đổi chỗ từ, lợi thế biến mất hoặc không chắc chắn.
3. **Độ lớn:** mọi khác biệt giữa hai phương pháp (thường 0–4 điểm) **nhỏ hơn nhiều** so với khác biệt giữa các bộ dữ liệu. Cùng một model, điểm có thể là 86 (STS17), 60 (STS22), 52 (ViSTS) hay gần đoán bừa (PAWS). **Dữ liệu khó hay dễ ảnh hưởng mạnh hơn nhiều so với việc chọn SimCSE hay DiffCSE.**

---

# Phần C: Phân tích vì sao

## C1. Khoảng cách giữa DiffCSE và SimCSE là thật hay do may rủi?

**Câu hỏi.** Bài báo nói DiffCSE hơn SimCSE 2,24 điểm. Nhưng bài báo chỉ train mỗi model **một lần**. Nhóm cũng train một lần. Liệu 2,24 điểm có phải do may rủi của lần train?

**Bằng chứng nhóm có.**
- **Bảng B3:** model công khai cho DiffCSE hơn đều. Model nhóm, cùng công thức, thì không.
- **Ablation (A7.3):** đổi λ hay tỉ lệ che chỉ một chút là STS-B dev đã nhảy lên xuống 1–2 điểm không theo quy luật. **Mức "nhiễu" giữa các lần train cỡ 1–2 điểm, ngang với lợi thế mà bài báo báo cáo.**
- **SimCSE của nhóm mạnh hơn SimCSE trong bài báo** (77,98 so với 76,16), một phần nhờ BatchNorm (+1,94 điểm, A7.3c). Tức là mốc so sánh trong bài báo có thể hơi yếu.

**Diễn giải (giả thuyết):**
- Model tác giả công bố nhiều khả năng là một lần train "tốt".
- Lần train của nhóm là một lần ngẫu nhiên.
- Môi trường khác chỉ một phần: DiffCSE-BERT của nhóm được train trên **đúng loại card của bài báo** (RTX 2080 Ti) mà vẫn thấp hơn bài báo, nên khác card khó là nguyên nhân chính. SimCSE-BERT và hai model RoBERTa của nhóm train trên RTX 8000; train fp16 có thể cho kết quả hơi khác giữa các loại card, nhưng chưa được kiểm chứng riêng.

**Kết luận an toàn.**
- **Đúng:** "Model DiffCSE tác giả công bố tốt hơn model SimCSE công bố khoảng 2 điểm."
- **Chưa đủ bằng chứng:** "Phương pháp DiffCSE tốt hơn phương pháp SimCSE." Muốn khẳng định cần train mỗi phương pháp nhiều lần (nhiều seed) rồi so trung bình. Cả bài báo lẫn nhóm đều chưa làm.

## C2. DiffCSE thắng ở loại cặp câu nào? Câu trùng nhiều từ

**Câu hỏi.** DiffCSE được dạy phát hiện "từ bị thay". Vậy nó có giỏi hơn ở những cặp câu **gần giống hệt về chữ nhưng khác nghĩa** không?

**Cách làm.**
1. Với mỗi cặp câu STS-B test, đo **độ trùng từ**: số từ chung chia cho tổng số từ khác nhau của cả hai câu. 0 là không chung từ nào, 1 là cùng bộ từ.
2. Chia 1.379 cặp thành 3 nhóm gần bằng nhau: trùng ít, trùng vừa, trùng nhiều. Không chia đều được hoàn toàn vì nhiều cặp có độ trùng đúng bằng 1/3 hoặc 1/2.
3. Đo Spearman trong từng nhóm.

**Kết quả** (bản công khai, BERT):

| Nhóm | Số cặp | Điểm người chấm trung bình | SimCSE | DiffCSE | DiffCSE − SimCSE |
|---|---:|---:|---:|---:|---|
| Trùng ít (độ trùng < 1/3) | 447 | 1,62 | 76,45 | 79,55 | +3,09 (chưa chắc) |
| Trùng vừa (1/3 đến dưới 1/2) | 458 | 2,58 | 62,75 | 67,46 | **+4,71 ✱** |
| **Trùng nhiều (từ 1/2 trở lên)** | 474 | 3,56 | 60,62 | 68,77 | **+8,15 ✱** |

Bản nhóm tự train cho DiffCSE − SimCSE lần lượt: +0,58 / −0,96 / +0,05, tức là không khác nhau.

**Kết quả nói gì.**
- **Cặp trùng nhiều từ khó hơn hẳn cặp trùng ít:** ở nhóm trùng vừa và trùng nhiều, mọi model chỉ đạt khoảng 60–73, so với 76–80 ở nhóm trùng ít. (Một nửa số model thấp nhất ở nhóm trùng vừa, nửa còn lại ở nhóm trùng nhiều.) Hai câu nhìn gần giống nhau, chỉ khác một hai từ quyết định nghĩa, ví dụ "higher" với "lower", hay "friday" với "wednesday". Model dễ bị chữ giống nhau đánh lừa.
- **DiffCSE công khai hơn SimCSE rõ nhất ở đúng nhóm khó này** (+8,15 điểm), và lợi thế tăng dần từ nhóm trùng ít sang trùng nhiều. Điều này **khớp với lập luận của bài báo**: bài tập "đoán từ bị thay" dạy model chú ý tới những từ khác nhau.
- **Nhưng bản nhóm tự train không có hiện tượng này.** Cơ chế có thể đúng, nhưng lần train của nhóm không thể hiện được.

## C3. Độ dài văn bản ảnh hưởng thế nào?

**Câu hỏi.** Model học trên câu ≤ 32 token. Gặp câu dài hay văn bản dài thì sao? DiffCSE có bị ảnh hưởng khác SimCSE không?

**Kết quả 1: STS-B test** (chia đôi theo độ dài, mốc 13 token):

| | Câu ngắn (≤ 13 token, 783 cặp) | Câu dài (> 13 token, 596 cặp) |
|---|---:|---:|
| SimCSE-BERT công khai | 80,64 | 70,72 |
| DiffCSE-BERT công khai | 84,36 | 74,07 |
| DiffCSE − SimCSE | **+3,73 ✱** | **+3,35 ✱** |

- **Câu dài khó hơn:** mọi model tụt khoảng 10 điểm từ nhóm câu ngắn sang nhóm câu dài, dù "câu dài" ở đây vẫn chỉ khoảng 14–46 token.
- **Lợi thế không đổi:** DiffCSE công khai vẫn giữ lợi thế khoảng 3,5 điểm ở cả hai nhóm. Độ dài làm khó cả hai như nhau, không làm mất lợi thế.

**Kết quả 2: STS22** (bài báo, chia theo độ dài bài dài hơn trong cặp):

| | 129–512 token (80 cặp) | > 512 token, bị cắt bớt (112 cặp) |
|---|---:|---:|
| SimCSE-BERT công khai | 56,09 | 58,89 |
| DiffCSE-BERT công khai | 60,06 | 61,28 |
| SimCSE-BERT nhóm | 59,83 | 60,84 |
| DiffCSE-BERT nhóm | 59,46 | 60,46 |

(Nhóm ≤ 128 token chỉ có 5 cặp, quá ít để tính.)

- **Văn bản dài khó như nhau:** cả hai nhóm độ dài đều cho khoảng 56–62, và các model sát nhau.
- **Bị cắt không làm tệ hơn:** nhóm bị cắt bớt (> 512 token) **không** tệ hơn nhóm không bị cắt. Có thể phần đầu bài báo (tiêu đề, đoạn mở) đã chứa ý chính.

**Vì sao (giả thuyết).** Cả SimCSE lẫn DiffCSE dùng **cùng** encoder, **cùng** dữ liệu train toàn câu ngắn. Việc "tóm ý cả văn bản dài vào một vector" chưa từng được dạy, nên cả hai cùng yếu như nhau. Bài tập riêng của DiffCSE (phát hiện từ bị thay trong một câu) không liên quan tới việc này.

## C4. PAWS: vì sao mọi model gần như đoán bừa?

**Phát hiện 1: hai câu dùng cùng bộ từ ở cả hai nhãn.**
- Độ trùng từ trung bình là **0,894 ở cả cặp cùng nghĩa lẫn cặp khác nghĩa**, giống hệt nhau.
- Nếu chỉ dựa vào độ trùng từ để đoán, AP là 42,70, bằng đoán bừa.
- Vậy model **không thể** dựa vào "chữ có giống không", mà phải hiểu **thứ tự và vai trò** của từ.

**Phát hiện 2: model cho mọi cặp cosine khoảng 0,99.**

| Model | AP | Cosine trung bình, cặp cùng nghĩa | Cosine trung bình, cặp khác nghĩa | Chênh |
|---|---:|---:|---:|---:|
| SimCSE-BERT công khai | 52,52 | 0,975 | 0,969 | 0,006 |
| DiffCSE-BERT công khai | 50,84 | 0,991 | 0,989 | 0,002 |
| SimCSE-BERT nhóm | 48,40 | 0,991 | 0,989 | 0,001 |
| DiffCSE-BERT nhóm | 49,28 | 0,991 | 0,989 | 0,001 |

**Đọc bảng:**
- **Gần như không phân biệt được:** cosine của cặp cùng nghĩa chỉ cao hơn cặp khác nghĩa **0,001–0,006**, tức model gần như không phân biệt được hai loại.
- **DiffCSE dồn cosine sát 1 hơn:** cosine của DiffCSE công khai (0,99) cao hơn của SimCSE công khai (0,97). Đây đúng là hiện tượng "không gian bị ép" mà bài báo tự nhận (A7.4). Khi mọi cặp đều dồn sát 1,0 thì khoảng trống để phân biệt càng hẹp.

**Vì sao DiffCSE không giúp được.**
1. **"Thay từ" khác "đổi chỗ từ".** Generator của DiffCSE chỉ thay một từ tại chỗ (vị trí không đổi), không bao giờ hoán đổi hai từ. Vì vậy model **chưa từng được dạy** rằng "A đổ vào B" khác "B đổ vào A". Lời hứa "nhạy với khác biệt nhỏ" chỉ đúng với **đúng loại** khác biệt đã dùng khi train.
2. **Phần dùng chung của hai phương pháp (contrastive với dropout)** chỉ dạy "cùng một câu thì cùng vector", không dạy gì về thứ tự từ.
3. **Vector [CLS]** của các model này nhìn chung giống "túi từ" hơn là "cấu trúc câu", nên đổi chỗ từ ít làm vector thay đổi (giả thuyết, phù hợp với cosine gần như không đổi ở bảng trên).

## C5. Tiếng Việt: vì sao model tiếng Anh gặp khó?

**Cách làm.** Cho tokenizer (bộ cắt chữ) của từng model đọc 2.488 câu tiếng Việt và 2.551 câu tiếng Anh, cùng lấy từ STS-B. Đếm số token và xem chữ bị biến đổi ra sao.

| Tokenizer của | Số token/câu, Việt (Anh) | Số token/từ, Việt (Anh) | % câu sẽ bị cắt nếu giới hạn 32 token như lúc train*, Việt (Anh) |
|---|---|---|---|
| BERT tiếng Anh (SimCSE/DiffCSE-BERT) | 24,1 (12,4) | 1,78 (1,09) | 22,3% (4,2%) |
| RoBERTa tiếng Anh (SimCSE/DiffCSE-RoBERTa) | 52,7 (13,0) | 3,89 (1,15) | 79,9% (5,3%) |
| mBERT đa ngôn ngữ | 16,9 (13,9) | 1,25 (1,23) | 10,5% (6,3%) |

\* Cột cuối tính cả 2 token đặc biệt mà model luôn thêm vào đầu và cuối câu, giống như lúc train.

**Ba nguyên nhân:**

1. **BERT tiếng Anh xóa dấu tiếng Việt.** Tokenizer này viết thường và bỏ dấu mọi chữ:
   - "Một nhóm đàn ông chơi bóng đá trên bãi biển." → "mot nhom đan ong choi bong đa tren bai bien."
   - Số từ tiếng Việt khác nhau giảm từ 2.807 xuống 1.865. Hàng loạt từ khác nghĩa bị gộp làm một: **đòi, đói, đôi, đối, đồi, đổi, đội, đới, đời, đợi** đều thành **"đoi"**.
   - Mất dấu nghĩa là mất nghĩa, và model không thể phân biệt lại được.
2. **RoBERTa giữ dấu nhưng băm nát từ.** Mỗi chữ có dấu bị tách thành các mảnh byte vô nghĩa, ví dụ "Một" thành `M á » Ļ t`. Trung bình 3,9 mảnh cho mỗi từ, và **80% câu sẽ bị cắt** nếu áp giới hạn 32 token như lúc train. Điều này phù hợp với việc RoBERTa (49–51 điểm) thấp hơn BERT (51–54) trên tiếng Việt. Đây là giả thuyết, nhóm chưa tách riêng được từng nguyên nhân.
3. **mBERT biết tiếng Việt.** Nó giữ nguyên từng từ ("Một nhóm đàn ông chơi bóng đá…" vẫn còn nguyên từng từ), chỉ 1,25 token mỗi từ, gần bằng tiếng Anh. Nhờ vậy dù **chưa được tinh chỉnh gì** vẫn đạt 57,21, hơn mọi model tiếng Anh.

**Kết luận.** Trên tiếng Việt, khác biệt giữa SimCSE và DiffCSE (dưới 2 điểm) **nhỏ hơn nhiều** so với khác biệt do model nền có biết tiếng Việt hay không (khoảng 4–9 điểm so với mBERT). Đầu vào đã hỏng ngay từ bước cắt chữ, nên phương pháp train nào cũng không cứu được. Muốn làm tốt tiếng Việt phải bắt đầu từ một model đa ngôn ngữ hoặc tiếng Việt.

## C6. Các trường hợp model làm sai (failure cases), theo từng bộ dữ liệu

**Cách tìm.**
- Với mỗi bộ, xếp các cặp câu theo cosine của model và theo điểm người chấm, rồi đổi thứ hạng ra phần trăm từ 0 đến 1.
- "Lỗi" là cặp có hai thứ hạng này lệch nhau nhiều nhất.

Ví dụ "người: 0,97 · DiffCSE: 0,30" nghĩa là người chấm thấy cặp này giống nhau hơn 97% các cặp khác, nhưng DiffCSE chỉ xếp nó ở mức 30%. Cột "kiểu lỗi" là **nhận định của nhóm** khi đọc câu, không phải nhãn đã được kiểm chứng.

**Câu hỏi chung trước khi xem ví dụ: DiffCSE và SimCSE có sai cùng chỗ không?**
- **Bản công khai:** lấy 50 cặp DiffCSE sai nặng nhất trên mỗi bộ, đếm xem SimCSE cũng sai rõ ở bao nhiêu cặp.
  - **STS-B: 40/50 cặp.** Đây là dấu hiệu rõ, vì nếu chọn ngẫu nhiên thì SimCSE chỉ sai rõ ở khoảng 13% số cặp.
  - **STS22:** 35/50 cặp.
  - **Tiếng Việt (STS-B và SICK-R):** 50/50 cặp, trong khi bình thường SimCSE chỉ sai rõ ở khoảng 26% số cặp. Đây là dấu hiệu rõ.
  - **PAWS:** cũng 50/50 cặp, nhưng con số này **không nói được nhiều**. Trên PAWS, SimCSE vốn gần như đoán bừa nên đã sai rõ ở khoảng 65% số cặp, và trùng nhiều là chuyện đương nhiên.
  - **BIOSSES và STS17:** chỉ 14/50 cặp vượt ngưỡng "sai rõ", nhưng phần lớn vẫn nằm trong nhóm sai nặng của SimCSE.
- **Bản nhóm:** **không có cặp nào** mà một model đúng rõ còn model kia sai rõ.
- **Kết luận:** **hai phương pháp phần lớn sai cùng chỗ**, rõ nhất ở STS-B. Chúng có cùng điểm yếu, vì dùng chung encoder, chung dữ liệu và chung phần contrastive.

### STS-B test (bộ chuẩn tiếng Anh)

| Cặp câu | Người chấm | DiffCSE | SimCSE | Kiểu lỗi |
|---|---|---|---|---|
| "kl shares **higher** at **mid-afternoon**" / "kl shares **lower** at **mid-morning**" | 1,6/5 (0,29) | cosine 0,964 (0,91) | 0,928 (0,90) | Từ trái nghĩa trong cùng khung câu |
| "china stocks close **lower** on **friday**" / "china stocks close **higher** on **wednesday**" (bản nhóm) | 1,8/5 (0,31) | 0,968 (0,92) | 0,948 (0,85) | Như trên |
| "**yes**, there is a rule against this." / "there's **no** rule against it." | 1,0/5 (0,20) | 0,949 (0,84) | 0,875 (0,77) | Phủ định |
| "it's also a matter of **taste**." / "it's definitely just a matter of **preference**." | 5,0/5 (0,97) | 0,838 (0,31) | 0,584 (0,18) | Cùng nghĩa nhưng khác chữ |
| ✔ DiffCSE đúng, SimCSE sai: "he was referring to john s. reed, the former citicorp chief executive…" / "next week, john s. reed, the former citicorp chief executive… will take up his position." | 4,0/5 (0,79) | 0,932 (0,75) | 0,638 (0,26) | Câu dài, nhiều chi tiết trùng |

**Đọc bảng:**
- **Đổi đúng từ quyết định nghĩa:** ở hai cặp chứng khoán (higher/lower, friday/wednesday), chỉ đổi đúng một hai từ quyết định nghĩa mà cả hai model đều cho cosine cao (~0,95). **DiffCSE còn cao hơn SimCSE.** Điều này trái với kỳ vọng, vì DiffCSE lẽ ra phải nhạy với từ bị thay.
  - Có thể vì từ trái nghĩa ("higher"/"lower") thường đứng ở cùng ngữ cảnh. Generator khi điền từ cũng hay thay một từ bằng từ trái nghĩa của nó, nên model học cách coi chúng "na ná nhau".
- **Phủ định:** "yes, there is" và "there's no" là điểm yếu cũ mà bài báo tự nhận.
- **Cùng nghĩa khác chữ:** "taste" và "preference" là ngược lại, cùng nghĩa nhưng khác chữ, và cả hai model đánh giá thấp. Model vẫn dựa nhiều vào việc chữ có giống nhau không.
- **Ví dụ DiffCSE thắng:** cặp câu dài về "john s. reed", nơi DiffCSE nhận ra hai câu cùng nói một sự việc còn SimCSE thì không.

### BIOSSES (y sinh)

| Cặp câu | Người chấm | DiffCSE | SimCSE | Kiểu lỗi |
|---|---|---|---|---|
| "…Craf is essential for **Kras G12D-induced NSCLC**." / "…Craf is essential for the onset of **Kras-driven non-small cell lung cancer**." | 4,0/4 (0,98) | 0,844 (0,41) | 0,670 (0,46) | Từ viết tắt chuyên ngành |
| "This form of necrosis, also termed **necroptosis**, requires… RIP1… RIP3" / "…necroptosis could be induced via modulating RIP1 and RIP3." | 4,0/4 (0,98) | 0,862 (0,53) | 0,588 (0,26) | Cùng ý, khác cách viết |
| "**miR-Vec constructs** were described before…" / "The **pMSCV-blast-miR plasmids**… were constructed as described previously." | 1,0/4 (0,19) | 0,890 (0,74) | 0,726 (0,65) | Khác nội dung, cùng văn phong |

**Đọc bảng:**
- **Thiếu kiến thức chuyên ngành:**
  - Model **không biết NSCLC chính là "non-small cell lung cancer"**, nên một cặp chuyên gia chấm điểm tối đa lại bị xếp ở giữa.
  - Ngược lại, hai câu đều mô tả "đã tạo plasmid như mô tả trước đây" có **văn phong giống nhau** nhưng nói về hai thứ khác nhau, và model coi là giống.
- **Câu dài:** 84% số cặp của BIOSSES có câu dài hơn 32 token, và tỉ lệ này trong các lỗi nặng cũng đúng bằng 84%. Vậy không thể nói riêng các lỗi nặng là do câu dài.

### STS17 (câu đời thường)

| Cặp câu | Người chấm | DiffCSE | SimCSE | Kiểu lỗi |
|---|---|---|---|---|
| "A **man** is carrying a canoe with a **dog**." / "A **dog** is carrying a **man** in a canoe." | 1,8/5 (0,41) | 0,987 (0,99) | 0,965 (0,96) | Đổi vai: ai chở ai |
| "Someone is **on** a blanket." / "The person is **making** a blanket." | 1,4/5 (0,31) | 0,951 (0,83) | 0,911 (0,85) | Đổi quan hệ, giữ danh từ |
| ✔ DiffCSE đúng hơn: "A person is on a **baseball** team." / "A person is playing **basketball** on a team." | 2,4/5 (0,55) | 0,890 (0,60) | 0,677 (0,31) | Đổi một từ quan trọng |

**Đọc bảng:**
- **Đổi vai là lỗi tiêu biểu nhất:** "người chở chó" và "chó chở người" được **mọi model (cả bản nhóm)** xếp vào top 1–4% giống nhau nhất, cosine gần 0,99. Cùng loại lỗi với PAWS: **đổi vai, đổi thứ tự là điểm mù**.
- **Ngược lại**, khi khác biệt là **một từ bị thay** ("baseball" và "basketball"), DiffCSE đánh giá đúng hơn SimCSE. Đây đúng là loại khác biệt nó được dạy.

### STS22 (bài báo dài)

| Cặp văn bản | Người chấm | DiffCSE | SimCSE | Kiểu lỗi |
|---|---|---|---|---|
| Bài về vụ một bé gái mất tích ở South Carolina / "**DAILY NEWSLETTER** All the news you need to know, every day. By clicking Sign Up, I confirm…" | 4,0/4 (0,82) | 0,662 (0,00) | 0,360 (0,02) | **Lỗi của dữ liệu** |
| "Want to enjoy 'Zen' reading… **Subscribe today**" / Bài của AP về vụ kiện ông Trump | 4,0/4 (0,82) | 0,665 (0,01) | 0,284 (0,00) | **Lỗi của dữ liệu** |
| Bài về danh hài Tim Brooke-Taylor qua đời / "**Too Many Requests** Being an automatic bot…" (bản nhóm) | 4,0/4 (0,82) | 0,720 (0,04) | 0,708 (0,04) | **Lỗi của dữ liệu** |

**Đọc bảng:**
- **Lỗi nằm ở dữ liệu, không phải ở model.** Các lỗi "nặng nhất" ở STS22 thực chất là **trang web thu thập bị hỏng**. Một phía của cặp là trang "đăng ký nhận bản tin" hay thông báo "quá nhiều yêu cầu" chứ không phải bài báo.
- **Có vẻ người chấm đã đọc bài thật**, và chấm hai bài là cùng chủ đề (4/4). Model chỉ thấy đoạn rác nên cho cosine thấp, và như vậy là **đúng** với văn bản nó được đưa.
- **Bài học:** trước khi đổ lỗi cho model, phải kiểm tra chất lượng dữ liệu.

### PAWS

| Cặp câu | Nhãn | DiffCSE | SimCSE | Kiểu lỗi |
|---|---|---|---|---|
| "The river **Suceava** is a tributary of the River **Ascunsu**…" / "The river **Ascunsu** is a tributary of the River **Suceava**…" | 0 (khác nghĩa) | 0,998 (0,88) | 0,936 (0,09) | Đổi chỗ hai tên riêng |
| "It is present in Asia in Japan ." / (giống hệt) | 0 (khác nghĩa) | 1,000 | 1,000 | **Lỗi nhãn của dữ liệu** |
| "For the men involved, it was a small-scale "**Dunkirk**"…" / "…it was achieved a small-scale "**Dünkirchen**"…" | 1 (cùng nghĩa) | 0,910 (0,00) | 0,754 (0,00) | Dịch đi dịch lại tạo ra từ lạ |

**Đọc bảng:**
- **Đổi chỗ hai tên riêng:** ở cặp Suceava–Ascunsu, DiffCSE coi hai câu gần như giống hệt (cosine 0,998). Lần này SimCSE công khai lại xếp đúng (0,09). Đây là minh họa rõ nhất cho mục C4.
- **Lỗi nhãn:** có **4 cặp hai câu giống hệt nhau từng chữ mà nhãn lại là "khác nghĩa"**, và 9 cặp giống hệt có nhãn "cùng nghĩa". Đây là lỗi nhãn của bộ dữ liệu, model không thể đúng ở những cặp này.
- **Từ lạ do dịch:** quá trình dịch đi dịch lại sinh ra từ lạ ("Dünkirchen" thay cho "Dunkirk"), khiến hai câu cùng nghĩa bị coi là khác.

### ViSTS (tiếng Việt)

| Cặp câu | Người chấm | DiffCSE | SimCSE | Kiểu lỗi |
|---|---|---|---|---|
| "Người đó đang **chải** mèo" / "Một người đang **đánh răng** một con mèo" | 5,0/5 (0,99) | 0,887 (0,08) | 0,786 (0,07) | Có vẻ là lỗi dịch |
| "Người phụ nữ đang vẽ bóng mắt." / "…đang vẽ bút chì trên **eyeshadow**" | 5,0/5 (0,99) | 0,897 (0,12) | 0,773 (0,05) | Còn sót từ tiếng Anh |
| "Người đàn ông đang nhấc gậy." / "Một người đàn ông đang nâng **barbells**" | 4,9/5 (0,95) | 0,894 (0,10) | 0,735 (0,03) | Như trên |
| "Hãy xem đây:" / "Nhìn kìa." | 5,0/5 (0,97) | 0,689 (0,00) | 0,466 (0,00) | Cùng nghĩa, không chung chữ nào |
| "Vâng, bạn **phải** nộp tờ khai thuế ở Canada." / "Bạn **không bắt buộc** phải nộp tờ khai thuế…" | 1,0/5 (0,20) | 0,958 (0,72) | 0,852 (0,37) | Phủ định |
| ✔ DiffCSE đúng hơn: "Một con chó nâu đang chạy qua bụi rậm" / "Một con chó, màu nâu, đang chạy qua bụi cây" | 5,0/5 (0,99) | 0,968 (0,67) | 0,856 (0,24) | Cùng nghĩa, khác vài từ |

**Đọc bảng:**
- **Lỗi từ bản dịch:**
  - "brushing a cat" (chải lông mèo) bị dịch thành "đánh răng một con mèo".
  - Bản dịch còn sót từ tiếng Anh ("eyeshadow", "barbells").
  - Nhóm còn thấy 12 cặp bị lặp lại trong STS-B tiếng Việt. Có vẻ do hai câu tiếng Anh khác nhau được dịch ra cùng một câu tiếng Việt, ví dụ "Một người đàn ông đang chơi trống / guitar" xuất hiện hai lần với hai điểm khác nhau (2,2 và 1,8).
- **Lỗi từ model:**
  - Phủ định ("phải" và "không bắt buộc"): DiffCSE sai nặng hơn SimCSE.
  - Cặp "Hãy xem đây" / "Nhìn kìa" không chung chữ nào, sau khi bị xóa dấu thì càng khó.
- **Ví dụ DiffCSE thắng:** khi hai câu chỉ khác vài từ ("bụi rậm" và "bụi cây", thêm dấu phẩy), DiffCSE nhận ra cùng nghĩa tốt hơn SimCSE.

### Tổng hợp các kiểu lỗi

| Kiểu lỗi | Thấy ở | DiffCSE có tốt hơn SimCSE không? |
|---|---|---|
| Thay một từ quan trọng ("baseball" và "basketball") | STS-B, STS17, ViSTS | **Có**, thường tốt hơn. Đúng thứ nó được dạy. |
| Từ trái nghĩa trong cùng khung câu ("higher" và "lower") | STS-B | **Không**, còn tệ hơn |
| Phủ định ("phải" và "không bắt buộc", "yes" và "no") | STS-B, ViSTS | **Không** |
| Đổi chỗ, đổi vai ("người chở chó" và "chó chở người") | STS17, PAWS | **Không** |
| Thuật ngữ, từ viết tắt (NSCLC) | BIOSSES | Không khác |
| Cùng nghĩa nhưng khác chữ hoàn toàn | STS-B, ViSTS | Không khác (cả hai yếu) |
| Lỗi dữ liệu (trang hỏng, nhãn sai, dịch sai) | STS22, PAWS, ViSTS | Không áp dụng (không phải lỗi model) |

## C7. Vì sao số nhóm tự train lệch số bài báo

| Hiện tượng | Giải thích có thể (chưa kiểm chứng riêng từng nguyên nhân) |
|---|---|
| DiffCSE nhóm thấp hơn bài báo 1–2 điểm | Mỗi bên chỉ train một lần. Model công bố có thể là một lần train "tốt". Không phải do khác card: DiffCSE-BERT của nhóm train trên RTX 2080 Ti, đúng loại card của bài báo. |
| SimCSE nhóm cao hơn bài báo 1,8 điểm | Nhóm train SimCSE **có BatchNorm** (thí nghiệm A7.3c cho thấy BatchNorm giúp SimCSE thêm khoảng 2 điểm). Bài báo không nói rõ hàng "SimCSE tự train lại" dùng cấu hình nào. |
| Các thí nghiệm λ, tỉ lệ che, generator không có xu hướng rõ | Chênh lệch giữa các cấu hình (1–2 điểm) ngang với mức dao động của một lần train. |
| Bỏ phần contrastive: nhóm 30,91 so với bài báo 54,48 | Nhóm giữ λ = 0,005 khi bỏ contrastive, bài báo không nói. Điểm cao nhất của nhóm nằm ngay ở lần đo đầu tiên, rồi giảm dần trong suốt quá trình train. |
| Alignment/uniformity của SimCSE khác bài báo | Không rõ bài báo dùng bản SimCSE nào. Với DiffCSE thì khớp. |

**Điểm mạnh của phần tái lập:** đo lại model công bố trên STS và transfer **khớp bài báo tới 0,01 điểm** (A7.1). Vì vậy khác biệt ở các bảng STS/transfer đến từ **bước train**, không phải từ cách đo. (Riêng alignment/uniformity của SimCSE thì lệch bài báo, xem bảng trên.)

## C8. Tổng kết: vì sao kết quả khác nhau

1. **Do lần train, không hẳn do phương pháp.** Lợi thế khoảng 2 điểm của DiffCSE thấy rõ ở model tác giả công bố, nhưng không lặp lại khi nhóm train lại theo đúng công thức. Dao động giữa các lần train cũng cỡ 1–2 điểm. Cần train nhiều lần mới kết luận được về phương pháp.
2. **Do loại khác biệt giữa hai câu.** DiffCSE được dạy phát hiện **từ bị thay**, nên giỏi hơn khi hai câu khác nhau đúng kiểu đó (nhóm câu trùng nhiều từ trên STS-B: +8,15; "baseball" và "basketball"). Nó **không** giỏi hơn với **đổi chỗ / đổi vai** (PAWS, "người chở chó"), **phủ định** hay **từ trái nghĩa**, vì những kiểu này không có lúc train.
3. **Do độ dài và chủ đề.** Model chỉ học câu Wikipedia ngắn (≤ 32 token). Bài báo dài (STS22, trung vị 591 token) và văn bản y sinh (BIOSSES) làm khó mọi model như nhau.
4. **Do ngôn ngữ và cách cắt chữ.** Trên tiếng Việt, tokenizer tiếng Anh xóa dấu hoặc băm nát từ. Khác biệt do model nền (khoảng 4–9 điểm) lớn hơn nhiều so với khác biệt giữa hai phương pháp (dưới 2 điểm).
5. **Do chính dữ liệu đánh giá.** Một phần lỗi "nặng nhất" là lỗi của dữ liệu: trang web hỏng trong STS22, nhãn mâu thuẫn trong PAWS, câu dịch sai trong ViSTS. Khi so điểm trên bộ mới phải xem cả chất lượng bộ đó.

**Một câu để nhớ:** *DiffCSE giúp model nhận ra khi một từ trong câu bị thay. Nhưng thế giới còn nhiều cách khác để làm đổi nghĩa một câu (đổi chỗ, phủ định, nói dài, nói bằng ngôn ngữ khác), và với những cách đó DiffCSE không hơn SimCSE.*

---


## Phụ lục: nơi lưu số liệu gốc (dành cho người cần kiểm tra lại)

Mọi con số trong báo cáo đều có file gốc trong repo này:

| Nội dung | File |
|---|---|
| Toàn bộ bảng tái lập, mỗi bảng kèm file nguồn | `README.md` (mục Results), các thư mục `experiments/` |
| Model công bố trên 7 bộ STS | `experiments/2026-11-30-A01-public-sts-test/` |
| BIOSSES, STS17, STS22, PAWS | `experiments/2026-11-30-D11-new-en-public/`, `experiments/2026-12-01-D11-new-en-ours/`, `experiments/2026-12-03-D11-new-en-more/` |
| ViSTS (tiếng Việt) | `experiments/2026-12-03-D12-vists-existing/` |
| Phân tích phần C (so sánh ghép cặp, độ dài, PAWS, độ trùng từ, tokenizer, failure cases) | `experiments/2026-12-03-ANA-new-data/` |
| Tìm kiếm, alignment/uniformity | `experiments/2026-11-30-A15-public-analysis/`, `experiments/2026-12-01-A15-ours-analysis/` |
