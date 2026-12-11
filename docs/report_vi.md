# DiffCSE: tái lập, thử trên dữ liệu mới và phân tích

**Đồ án môn CS221 (Xử lý ngôn ngữ tự nhiên).** Cập nhật ngày 09/12/2026 (thêm thí nghiệm "sửa câu có kiểm soát" B4 và phân tích sâu C9).

**Bài báo:** Yung-Sung Chuang và cộng sự, *DiffCSE: Difference-based Contrastive Learning for Sentence Embeddings*, hội nghị NAACL 2022, trang 4207–4218.

**Báo cáo gồm ba phần:**
- **Phần A:** hiểu và trình bày lại bài báo. Bài toán là gì, trước đây người ta giải thế nào, còn thiếu gì, DiffCSE giải ra sao, kết quả chính. Phần này kèm kết quả nhóm kiểm lại.
- **Phần B:** thực nghiệm ngoài bài báo. Nhóm đem DiffCSE và SimCSE (phương pháp nền mà DiffCSE muốn vượt) đi thử trên 5 bộ dữ liệu bài báo không dùng. Thêm một bộ dữ liệu nhóm tự tạo, "sửa câu có kiểm soát" (B4), để đo trực tiếp vector câu nhạy với kiểu thay đổi nào.
- **Phần C:** phân tích vì sao kết quả khác nhau, kèm các ví dụ model làm sai, và phân tích sâu cơ chế của DiffCSE (C9).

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
2. **Tự train lại DiffCSE từ đầu** theo đúng công thức (1 triệu câu Wikipedia), rồi so với **SimCSE gốc** (model do tác giả SimCSE công bố), giống cách bài báo so ở bảng kết quả chính:
   - DiffCSE-BERT của nhóm đạt 77,45, hơn SimCSE gốc (76,25) **1,20 điểm**. Bài báo báo cáo hơn 2,24 điểm.
   - DiffCSE-RoBERTa của nhóm đạt 75,97, thấp hơn SimCSE gốc (76,56) 0,59 điểm.
   - Nghĩa là với BERT, **lần train của nhóm lặp lại được chiều của kết quả**, nhưng lợi thế nhỏ hơn bài báo. Với RoBERTa thì không.
3. **Thử trên 5 bộ dữ liệu mới**, gồm văn bản y sinh, câu ngắn đời thường, bài báo dài, cặp câu "đổi chỗ từ" và tiếng Việt. Kết quả:
   - DiffCSE (cả bản tác giả công bố lẫn DiffCSE-BERT nhóm train) thường nhỉnh hơn SimCSE gốc trên các bộ tiếng Anh dạng câu.
   - Ở các bộ khó nhất (đổi chỗ từ, bài báo dài, tiếng Việt), **cả hai cùng yếu**, và DiffCSE không còn lợi thế.
4. **Thí nghiệm "sửa câu có kiểm soát"** (1.000 câu, 8 kiểu sửa; B4) cho ra ba phát hiện chính:
   - **DiffCSE không nhạy hơn SimCSE khi câu bị thay từ**, dù đó chính là kiểu biến đổi nó được train. Với BERT, nó còn kém nhạy hơn.
   - **Thang cosine của hai model rất khác nhau:** với SimCSE gốc, hai câu ngẫu nhiên có cosine khoảng 0,32; với DiffCSE là 0,63–0,74. Không thể dùng chung một ngưỡng cosine cho hai model.
   - **λ lớn (cấu hình transfer) làm vector nhạy với hình thức bề mặt** (dấu câu, thứ tự từ) chứ không nhạy riêng với nghĩa. Điều này giải thích vì sao bài báo phải dùng hai cấu hình khác nhau.
5. **Phân tích ra 6 lý do** khiến kết quả khác nhau:
   - **Model nhạy với từ bị thay, không nhạy với từ bị đổi chỗ:** DiffCSE chỉ được dạy phát hiện *từ bị thay*. Vì vậy nó giỏi hơn khi hai câu khác nhau ở vài từ, nhưng không giỏi hơn khi các từ bị *đổi chỗ* hoặc câu bị phủ định.
   - **Lợi thế phụ thuộc lần train:** lợi thế ~2 điểm chỉ thấy đầy đủ ở model tác giả công bố; lần train của nhóm chỉ giữ được khoảng một nửa (BERT) hoặc không giữ được (RoBERTa). Rất có thể nó phụ thuộc vào "may rủi" của lần train.
   - **Văn bản dài và thuật ngữ chuyên ngành:** model chỉ học câu ngắn (tối đa 32 từ con), nên gặp văn bản dài hay thuật ngữ y sinh thì đều yếu.
   - **Tiếng Việt:** tokenizer của model tiếng Anh **xóa dấu** (đòi, đói, đôi, đổi… đều thành "đoi"). Lỗi nằm ở đầu vào nên phương pháp train nào cũng không cứu được.
   - **Lỗi của dữ liệu đánh giá:** một số "lỗi" của model thực ra là lỗi của chính dữ liệu, như trang web thu thập hỏng, nhãn mâu thuẫn hay câu dịch sai.
   - **Thiết kế của DiffCSE:** bài tập phụ chỉ bắt vector câu *chứa* thông tin về từng từ, không bắt câu bị sửa phải có vector *xa* hơn. Vì vậy "nhạy với thay đổi" không hiện ra ở cosine (C9).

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
  - **So nhiều lần:** khi so nhiều lần, vài dấu ✱ có thể xuất hiện do ngẫu nhiên. Với các cặp **bản công khai**, những chỗ có ✱ nhưng mất dấu nếu áp cách hiệu chỉnh nghiêm nhất (Bonferroni) được ghi là **"✱ yếu"**. Với các cặp **DiffCSE nhóm train và SimCSE gốc**, ✱ chỉ theo khoảng tin cậy 95%, chưa hiệu chỉnh.
  - **Một bản mỗi model:** vì vậy ✱ nói "*bản* DiffCSE này hơn *bản* SimCSE kia", chưa chắc nói được "*phương pháp* DiffCSE hơn *phương pháp* SimCSE".
  - **Không đo độ dao động giữa các lần train:** bootstrap chỉ lấy mẫu lại các cặp câu test, không cho biết train lại lần khác thì điểm dao động bao nhiêu.

**"Bản công khai", "SimCSE gốc" và "DiffCSE nhóm".**
- **Bản công khai:** model do chính tác giả DiffCSE và SimCSE đưa lên mạng.
- **SimCSE gốc:** model SimCSE do tác giả SimCSE công bố (`princeton-nlp/unsup-simcse-*`). Đây cũng là mốc mà bài báo DiffCSE dùng trong bảng kết quả chính (số SimCSE ở đó được lấy từ bài báo SimCSE). Nhóm đo lại model này và ra đúng số của bài báo (A7.1).
- **DiffCSE nhóm:** model DiffCSE nhóm tự train lại từ đầu theo đúng công thức trong bài báo, cùng 1 triệu câu Wikipedia và cùng thiết lập, train một lần (seed 42). Có hai bản: DiffCSE-BERT và DiffCSE-RoBERTa (thêm hai bản "cấu hình transfer" dùng ở A7.2 và B4).

Trong các bảng so sánh, cặp **"nhóm"** nghĩa là **DiffCSE nhóm train so với SimCSE gốc**.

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

### A7.2 Tự train lại DiffCSE từ đầu và so với SimCSE gốc

Nhóm train DiffCSE (BERT và RoBERTa) trên đúng 1 triệu câu, đúng thiết lập của bài báo, mỗi model một lần, rồi so với **SimCSE gốc**, đúng như bảng kết quả chính của bài báo:

| | DiffCSE nhóm | DiffCSE bài báo | SimCSE gốc | DiffCSE nhóm − SimCSE gốc | Bài báo: DiffCSE − SimCSE |
|---|---:|---:|---:|---:|---:|
| BERT, STS trung bình 7 bộ | 77,45 | 78,49 | 76,25 | **+1,20** | +2,24 |
| RoBERTa, STS trung bình 7 bộ | 75,97 | 78,21 | 76,56 | **−0,59** | +1,64 |
| BERT, transfer trung bình 7 bài (cấu hình transfer) | 86,71 | 86,86 | 85,82 | **+0,89** | +1,05 |

(Cột "SimCSE gốc" là số nhóm đo lại trên model SimCSE công bố, khớp bài báo tới 0,01.)

**Đọc bảng:**
- **Với BERT, lần train của nhóm cho cùng chiều với bài báo:** DiffCSE nhóm hơn SimCSE gốc ở cả STS (+1,20) lẫn transfer (+0,89). Lợi thế STS nhỏ hơn bài báo khoảng một nửa, còn lợi thế transfer gần bằng bài báo.
- **Với RoBERTa thì không:** DiffCSE-RoBERTa của nhóm thấp hơn bài báo 2,24 điểm và thua SimCSE gốc 0,59 điểm.
- DiffCSE của nhóm thấp hơn số bài báo 1–2 điểm trên STS. Nhóm **không train lại nhiều lần để cố đuổi theo số bài báo** (làm vậy là chọn kết quả cho đẹp). Số được báo cáo trung thực. Nguyên nhân có thể có nằm ở mục C7.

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
- Riêng với SimCSE, BatchNorm giúp ở nhóm nhiều hơn ở bài báo (+1,94 so với +0,75). Thí nghiệm này cũng cho thấy BatchNorm là một phần của "công thức train" DiffCSE mà SimCSE gốc không có, nên khi so DiffCSE với SimCSE gốc thì một phần chênh lệch có thể đến từ BatchNorm.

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
| SimCSE gốc, nhóm đo | 76,29 |
| DiffCSE bản công khai, nhóm đo | 79,90 |
| DiffCSE nhóm train | 78,87 |

- **Đọc kết quả:** ở bài toán tìm kiếm, DiffCSE hơn SimCSE ở cả bài báo (+1,03) lẫn khi nhóm đo (DiffCSE công khai +3,61 và DiffCSE nhóm train +2,58 so với SimCSE gốc). DiffCSE nhóm train cho đúng con số của bài báo (78,87).
- SimCSE gốc do nhóm đo thấp hơn số bài báo 1,55 điểm. Có thể bài báo dùng bản SimCSE tự train lại cho bảng này, và cách đo tìm kiếm của bài báo không được mô tả đầy đủ.

**Alignment và uniformity** (hai chỉ số đo hình dạng không gian vector, cả hai **càng nhỏ càng tốt**):
- **Alignment:** các cặp câu cùng nghĩa có vector sát nhau đến đâu.
- **Uniformity:** các vector có trải đều trong không gian không, hay dồn một chỗ.

| Model | Alignment | Uniformity |
|---|---:|---:|
| Bài báo: SimCSE | 0,177 | −2,313 |
| Bài báo: DiffCSE | 0,097 | −1,438 |
| SimCSE gốc, nhóm đo | 0,213 | −2,618 |
| DiffCSE bản công khai, nhóm đo | 0,097 | −1,459 |
| DiffCSE nhóm train | 0,093 | −1,389 |

**Đọc bảng:**
- Theo bài báo, DiffCSE thắng nhờ **alignment** (cặp cùng nghĩa sát nhau hơn) nhưng thua về **uniformity** (vector dồn lại, kém trải đều).
- Số nhóm đo cho **cùng chiều**: cả DiffCSE công khai lẫn DiffCSE nhóm train đều có alignment tốt hơn và uniformity kém hơn SimCSE gốc. DiffCSE khớp bài báo; SimCSE gốc thì lệch bài báo (có thể bài báo dùng bản SimCSE khác cho bảng này).
- Hệ quả dễ thấy: với DiffCSE, **gần như mọi cặp câu đều có cosine rất cao**. Bài báo gọi đây là không gian bị "ép" (squeeze). Phần C4 cho thấy điều này gây hại ra sao.
- Lưu ý: DiffCSE khác SimCSE gốc ở cả bài tập phụ lẫn công thức train (MLP có BatchNorm, learning rate…), nên bảng này chưa tách được hiện tượng "ép" là do phần nào.

## A8. Ưu điểm và nhược điểm của DiffCSE

**Ưu điểm**
- Ý tưởng gọn: chỉ thêm một bài tập phụ, không cần nhãn, model lúc dùng không to hơn SimCSE.
- Biến kiểu biến đổi "có hại" (thay từ) thành tín hiệu học có ích.
- Model tác giả công bố tốt hơn SimCSE trên bộ đo chuẩn (+2,24 điểm STS, +1 điểm transfer, +1 điểm tìm kiếm).
- Code và model công khai. Phần đánh giá tái lập rất dễ (nhóm khớp tới 0,01).

**Nhược điểm**
- **Train tốn hơn:** thêm generator và discriminator nên bộ nhớ và thời gian gần gấp đôi SimCSE.
- **Lợi thế mỏng và khó lặp lại:** nhóm train lại theo đúng công thức; DiffCSE-BERT chỉ hơn SimCSE gốc 1,20 điểm (bài báo 2,24), còn DiffCSE-RoBERTa thua SimCSE gốc 0,59 điểm. Ablation của nhóm dao động 1–2 điểm, ngang với lợi thế mà bài báo báo cáo.
- **Không gian vector bị ép:** cosine của mọi cặp đều cao, nên khó phân biệt các cặp "gần giống" với nhau (mục C4).
- **"Nhạy" chỉ theo nghĩa thông tin, không theo nghĩa khoảng cách:** loss chỉ bắt vector câu *chứa* thông tin về từng từ, không bắt câu bị thay từ phải có vector *cách xa*. Đo trực tiếp (B4), DiffCSE không dịch chuyển nhiều hơn SimCSE khi câu bị thay từ (C9).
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
- **6 model, 4 cặp so sánh DiffCSE với SimCSE**, mỗi loại có BERT và RoBERTa:
  - **Cặp công khai:** DiffCSE do tác giả công bố so với SimCSE gốc.
  - **Cặp nhóm:** DiffCSE nhóm tự train so với **cùng** SimCSE gốc đó (giống cách bài báo so ở bảng kết quả chính).
- **Cách lấy vector và đo:** vector câu lấy giống hệt bài báo. Tính cosine cho từng cặp rồi chấm bằng Spearman (với PAWS dùng AP), kèm khoảng tin cậy 95%.
- **Kiểm tra code đánh giá trước khi tin số:**
  - Nhóm chạy chính code mới trên STS-B test (bộ mà công cụ chuẩn của bài báo đã cho số). Kết quả lệch nhỏ hơn 0,002 điểm.
  - Phần tiếng Việt được kiểm tra lại bằng một script tính lại độc lập: toàn bộ số đều khớp.

**Cách đọc các bảng trong phần này:** mỗi bảng có 4 dòng (4 cặp model). Hai cột đầu là điểm của SimCSE và DiffCSE. Ở dòng "bản nhóm", cột SimCSE là SimCSE gốc (cùng số với dòng "bản công khai"), cột DiffCSE là DiffCSE nhóm train. Cột cuối là **hiệu DiffCSE − SimCSE**, kèm khoảng tin cậy và dấu ✱ nếu khác biệt là thật (xem mục 1).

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
| BERT, bản nhóm | 70,68 | 75,11 | +4,44 [−2,26; +10,72] |
| RoBERTa, bản công khai | 67,71 | 66,15 | −1,56 [−7,45; +3,92] |
| RoBERTa, bản nhóm | 67,71 | 66,95 | −0,76 [−7,32; +5,58] |

**Kết quả nói gì.**
- **So với bộ chuẩn:** điểm khoảng 66–76, thấp hơn các bộ STS chuẩn (khoảng 76–82). Văn bản chuyên ngành khó hơn với mọi model.
- **DiffCSE so với SimCSE:**
  - Với BERT, DiffCSE cao hơn (+5,15 ở bản công khai, +4,44 ở bản nhóm).
  - Với RoBERTa, DiffCSE lại thấp hơn (−1,56 và −0,76).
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
| BERT, bản nhóm | 83,90 | 85,48 | +1,58 [−0,75; +3,79] |
| RoBERTa, bản công khai | 81,82 | 82,21 | +0,40 [−1,88; +2,92] |
| RoBERTa, bản nhóm | 81,82 | 82,59 | +0,78 [−1,62; +3,47] |

**Kết quả nói gì.**
- **Điểm số:** mọi model đều đạt điểm cao (82–86), vì đây đúng là "sân nhà": câu ngắn, chủ đề phổ thông.
- **Bản công khai, BERT:** DiffCSE hơn SimCSE **+2,36 điểm**. Mức này gần bằng lợi thế bài báo báo cáo trên bộ chuẩn, nên model tác giả công bố **có vẻ mang được lợi thế sang bộ mới cùng loại**. Tuy nhiên đây là "✱ yếu": khoảng tin cậy chỉ vừa đủ không chạm 0 (+0,23), và nếu hiệu chỉnh cho việc so nhiều lần thì không còn chắc chắn. Với chỉ 250 cặp câu, nên coi đây là dấu hiệu chứ chưa phải bằng chứng.
- **Bản nhóm, BERT:** DiffCSE nhóm train cũng hơn SimCSE gốc (+1,58), cùng chiều nhưng nhỏ hơn, và không chắc chắn (không ✱).
- **RoBERTa:** chênh lệch nhỏ và không chắc chắn.

**Vì sao.** Khi dữ liệu giống dữ liệu gốc, model nào tốt trên bộ chuẩn thì tốt trên bộ mới: thứ tự trên STS17 giống thứ tự trên STS-B (A7.2). Lợi thế của DiffCSE nhóm train nhỏ hơn của bản công khai, đúng như trên bộ chuẩn (xem C1).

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
| BERT, bản nhóm | 59,74 | 61,34 | +1,60 [−0,57; +4,00] |
| RoBERTa, bản công khai | 60,21 | 60,78 | +0,57 [−1,30; +2,70] |
| RoBERTa, bản nhóm | 60,21 | 60,45 | +0,24 [−1,61; +2,19] |

**Kết quả nói gì.**
- **Mọi model đều tụt mạnh**, từ khoảng 80 trên STS-B xuống còn khoảng 60. Văn bản dài là điểm yếu chung.
- **6 model gần như bằng nhau** (59,7–61,8). Không khác biệt nào là chắc chắn (không ✱). DiffCSE-BERT nhỉnh hơn SimCSE gốc (+2,10 bản công khai, +1,60 bản nhóm) nhưng khoảng tin cậy chạm 0.
- Văn bản dài làm khó **mọi** model **như nhau**, nên bộ này không giúp phân biệt hai phương pháp.

**Vì sao.** Điểm khác chính của DiffCSE so với SimCSE là bài tập phụ "đoán từ bị thay". Bài tập này giúp nhận ra *một từ khác* trong *một câu ngắn*, không giúp tóm ý cả văn bản. Mục C3 phân tích sâu hơn theo độ dài. Mục C6 cho thấy nhiều lỗi nặng nhất ở bộ này thực ra là **lỗi của dữ liệu**, do trang web thu thập bị hỏng.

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
| BERT, bản nhóm | 52,52 | 49,28 | **−3,24 ✱** |
| RoBERTa, bản công khai | 48,22 | 49,20 | **+0,98 ✱** |
| RoBERTa, bản nhóm | 48,22 | 46,49 | **−1,73 ✱** |

**Kết quả nói gì.**
- **Đây là kết quả bất ngờ nhất.** Mọi model chỉ hơn mức đoán bừa (44,2) từ **2 đến 8 điểm**. Thực tế là **không model nào làm được bài này**.
- **Về dấu ✱:** mọi hiệu số đều được đánh dấu "khác biệt thật", vì 8.000 cặp là rất nhiều. Nhưng các hiệu này rất nhỏ (1–3 điểm), và 3/4 cặp là **DiffCSE thua SimCSE gốc** (chỉ DiffCSE-RoBERTa công khai thắng +0,98). "Khác biệt thật" ở đây chỉ có nghĩa là hai model khác nhau đôi chút; không model nào thật sự làm được bài.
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
| BERT, bản nhóm | 52,88 | 51,37 | **−1,51 [−1,98; −1,04] ✱** |
| RoBERTa, bản công khai | 49,21 | 51,03 | **+1,82 [+1,37; +2,26] ✱** |
| RoBERTa, bản nhóm | 49,21 | 49,88 | **+0,67 [+0,01; +1,36] ✱** |

Hai mốc để so sánh, dùng mBERT: một BERT **đa ngôn ngữ** (biết cả tiếng Việt) nhưng **chưa được tinh chỉnh** cho vector câu:

| Mốc | Điểm |
|---|---:|
| mBERT chưa tinh chỉnh, vector = trung bình các token | **57,21** |
| mBERT chưa tinh chỉnh, vector = token [CLS] (cách lấy giống SimCSE/DiffCSE) | 33,34 |

**Kết quả nói gì.**
- **Model tiếng Anh tụt mạnh:** chỉ còn **khoảng 48–54** điểm, so với khoảng 76–80 trên đúng các bộ này bằng tiếng Anh. Mất khoảng 25–30 điểm chỉ vì đổi ngôn ngữ.
- **Model chưa học gì nhưng biết tiếng Việt lại thắng:** mBERT chưa tinh chỉnh đạt 57,21, **cao hơn mọi model** SimCSE/DiffCSE. "Biết ngôn ngữ" quan trọng hơn "được dạy làm vector câu".
- **Cách lấy vector quan trọng không kém:** cùng mBERT đó, lấy vector [CLS] thì chỉ được 33,34.
- **DiffCSE so với SimCSE:** khác biệt nhỏ (dưới 2 điểm), dù đều có ✱ (vì có hơn 23.000 cặp). Với RoBERTa, DiffCSE nhỉnh hơn SimCSE gốc ở cả hai bản. Với BERT, DiffCSE công khai nhỉnh hơn còn DiffCSE nhóm train thì thua. Không có quy luật chung cho "phương pháp".

**Vì sao.** Mục C5 cho thấy nguyên nhân chính nằm ở **cách model cắt chữ (tokenizer)**:
- BERT tiếng Anh **xóa hết dấu tiếng Việt**.
- RoBERTa thì **băm mỗi từ thành 3–4 mảnh**.

Khi đầu vào đã hỏng như vậy, bài tập phụ của DiffCSE không bù lại được.

## B3. Tổng hợp: DiffCSE có hơn SimCSE không?

Hiệu DiffCSE − SimCSE trên từng bộ. **Dương** nghĩa là DiffCSE tốt hơn. ✱ nghĩa là khác biệt thật.

Mọi cột đều so với **SimCSE gốc**. Cột "công khai" dùng DiffCSE tác giả công bố, cột "nhóm" dùng DiffCSE nhóm tự train.

| Bộ dữ liệu | BERT công khai | DiffCSE-BERT nhóm vs SimCSE gốc | RoBERTa công khai | DiffCSE-RoBERTa nhóm vs SimCSE gốc |
|---|---|---|---|---|
| STS-B test (bộ chuẩn của bài báo) | **+3,74 ✱** | **+2,83 ✱** | **+2,16 ✱** | −1,04 |
| BIOSSES (y sinh) | +5,15 | +4,44 | −1,56 | −0,76 |
| STS17 (câu đời thường) | **+2,36 ✱ yếu** | +1,58 | +0,40 | +0,78 |
| STS22 (bài báo dài) | +2,10 | +1,60 | +0,57 | +0,24 |
| PAWS (đổi chỗ từ, AP) | **−1,68 ✱** | **−3,24 ✱** | **+0,98 ✱** | **−1,73 ✱** |
| ViSTS (tiếng Việt, tb 7 bộ) | **+0,68 ✱ yếu** | **−1,51 ✱** | **+1,82 ✱** | **+0,67 ✱** |

Ở hai cột "công khai", "✱ yếu" là chỗ có ✱ nhưng mất dấu nếu hiệu chỉnh nghiêm cho việc so nhiều lần (xem mục 1). Ở hai cột "nhóm", ✱ chỉ nghĩa là khoảng tin cậy 95% không chứa 0, chưa hiệu chỉnh. Lưu ý thêm: ViSTS STS-B là bản dịch của chính STS-B test, nên hai hàng này không hoàn toàn độc lập với nhau.

**Ba điều rút ra:**
1. **Theo cột:**
   - Hai cột BERT gần như cùng chiều: DiffCSE-BERT, cả bản tác giả công bố lẫn bản nhóm train, **hơn SimCSE gốc trên mọi bộ tiếng Anh dạng câu và văn bản** (STS-B, BIOSSES, STS17, STS22). Riêng STS-B là chắc chắn (✱) ở cả hai.
   - Bản nhóm train có lợi thế nhỏ hơn bản công khai (STS-B +2,83 so với +3,74), giống như trên bộ chuẩn ở A7.2.
   - Với RoBERTa, DiffCSE nhóm train gần như hòa hoặc thua SimCSE gốc. Vì vậy lợi thế **phụ thuộc vào từng lần train cụ thể** (C1).
2. **Theo hàng:** DiffCSE hơn rõ nhất trên **câu ngắn đời thường** (STS-B, STS17), đúng loại dữ liệu nó được thiết kế cho. Trên PAWS (câu đổi chỗ từ), DiffCSE thua SimCSE gốc ở 3/4 cặp. Trên tiếng Việt, kết quả không theo quy luật.
3. **Độ lớn:** mọi khác biệt giữa hai phương pháp (thường 0–4 điểm) **nhỏ hơn nhiều** so với khác biệt giữa các bộ dữ liệu. Cùng một model, điểm có thể là 86 (STS17), 60 (STS22), 52 (ViSTS) hay gần đoán bừa (PAWS). **Dữ liệu khó hay dễ ảnh hưởng mạnh hơn nhiều so với việc chọn SimCSE hay DiffCSE.**

## B4. Thí nghiệm thêm: "sửa câu có kiểm soát" — DiffCSE thật sự nhạy với cái gì?

### B4.1 Vì sao cần thí nghiệm này

Năm bộ dữ liệu ở B2 cho biết model **được bao nhiêu điểm**, nhưng không cho biết **vì sao**. Mỗi cặp câu trong STS hay PAWS khác nhau theo nhiều cách cùng lúc (thay từ, đổi chỗ, thêm bớt, đổi chủ đề…), nên không tách được model phản ứng với từng kiểu thay đổi ra sao.

Trong khi đó, **lời hứa cốt lõi** của DiffCSE (mục A5) rất cụ thể: vector câu phải **"nhạy" (equivariant) với kiểu biến đổi thay từ bằng MLM**, khác với SimCSE vốn bị dạy là "bất biến" với mọi nhiễu. Đây là một khẳng định có thể **kiểm tra trực tiếp**:

> Lấy một câu, sửa nó theo **đúng một kiểu**, rồi đo vector câu dịch chuyển bao nhiêu. Nếu DiffCSE nhạy hơn với "thay từ" thì vector của nó phải dịch chuyển nhiều hơn của SimCSE khi ta thay từ.

Thí nghiệm này **không train thêm gì**. Nó chỉ đánh giá các model đã có trên một bộ dữ liệu mới do nhóm tự tạo, nên vẫn thuộc hướng "đánh giá model có sẵn trên dữ liệu mới".

### B4.2 Cách làm

**Dữ liệu.** Lấy ngẫu nhiên (seed 42) **1.000 câu** trong STS-B test, mỗi câu dài 8–30 từ. Với mỗi câu, tạo các bản sửa sau, mỗi bản chỉ đổi **một yếu tố**:

| Kiểu sửa | Làm gì | Ví dụ thật (câu gốc → câu sửa) | Đổi nghĩa? | Số câu |
|---|---|---|---|---:|
| **Đối chứng** | bỏ hoặc thêm dấu chấm cuối câu | "the man is kissing and hugging the woman **.**" → "… the woman" | Không | 1.000 |
| **Thay 1 / 2 / 3 từ (MLM)** | che 1–3 từ, để DistilBERT (chính generator DiffCSE-BERT dùng khi train) điền từ khác | "two boys playing a game of **flag football**" → "… of **bull golf**" | Có | 1.000 mỗi mức |
| **Thay 1 từ ngẫu nhiên** | thay 1 từ (cùng vị trí với "thay 1 từ MLM") bằng một từ bất kỳ, thường vô nghĩa trong ngữ cảnh | "iran says nuclear **talks** to resume next month" → "… nuclear **liner** to resume …" | Có | 1.000 |
| **Đổi chỗ 2 từ** | hoán đổi 2 từ không kề nhau (cùng bộ từ, giống PAWS) | "iran warns of **spillover** of possible **war** on syria" → "iran warns of **war** of possible **spillover** on syria" | Có | 985 |
| **Xoá 1 từ** | bỏ 1 từ | "a woman is digging in **the** sand" → "a woman is digging in sand" | Thường ít | 1.000 |
| **Phủ định** | chèn "not" sau trợ động từ đầu tiên | "a person is on a baseball team" → "a person is **not** on a baseball team" | Có, ngược nghĩa | 482 |

Phủ định chỉ có 482 câu vì 440 câu không có trợ động từ để chèn "not" và 78 câu đã có sẵn từ phủ định.

**Model (chỉ dùng để đánh giá):**
- 6 model cấu hình STS, mỗi loại có BERT và RoBERTa: SimCSE gốc, DiffCSE công khai, DiffCSE nhóm train.
- 4 model DiffCSE **cấu hình transfer**, có trọng số bài tập phụ λ = 0,05 (lớn gấp 10 lần cấu hình STS λ = 0,005): 2 bản công khai và 2 bản nhóm (DiffCSE-BERT D03, DiffCSE-RoBERTa D04).

**Ba cách đo** (cần đủ ba vì các model có "thang cosine" rất khác nhau):

1. **Cosine nền.** Lấy 5.000 cặp câu ngẫu nhiên chẳng liên quan gì nhau và tính cosine trung bình. Con số này cho biết với model đó, "hai câu không liên quan" có cosine bao nhiêu. Model có cosine nền cao là model có không gian vector bị "ép": mọi câu đều nằm gần nhau.
2. **Độ nhạy.** Câu sửa bị đẩy ra xa câu gốc bao nhiêu, đo trên thang từ **0 = giống hệt câu gốc** tới **1 = xa như một câu ngẫu nhiên**. Cụ thể: độ nhạy = 1 − (cos(gốc, sửa) − cosine nền) / (1 − cosine nền). Nhờ trừ cosine nền, ta so được các model có thang cosine khác nhau. Đây là thước đo **chính**.
3. **AUC "tách nghĩa".** Xác suất model cho câu bị đổi nghĩa cosine **thấp hơn** câu chỉ đổi dấu chấm. 0,5 là không phân biệt được, 1 là luôn phân biệt được. Thước đo này **không phụ thuộc thang cosine**, dùng để kiểm tra chéo thước đo 2. Nếu hai thước đo cho kết quả ngược chiều, nhóm ghi là **"không kết luận"**.

Mọi hiệu số đều có khoảng tin cậy 95% bằng bootstrap ghép cặp trên 1.000 câu (cùng một tập câu cho cả hai model).

**Bốn giả thuyết, viết ra và khóa lại trước khi chạy thật:**
- **H1:** DiffCSE nhạy hơn SimCSE với "thay từ MLM" (đúng kiểu biến đổi nó được train), ở cả 3 mức 1, 2, 3 từ.
- **H2:** Lợi thế đó nhỏ đi hoặc mất đi với "đổi chỗ" và "phủ định" (kiểu biến đổi DiffCSE chưa từng thấy).
- **H3** (chỉ để kiểm tra code chạy đúng): thay càng nhiều từ, độ nhạy càng tăng.
- **H4:** DiffCSE cấu hình transfer (λ lớn) nhạy với "thay từ" hơn DiffCSE cấu hình STS (λ nhỏ).

Minh bạch: quy tắc chấm H2 đã được sửa một lần **trước khi chạy thật**, sau khi người review độc lập chỉ ra rằng cách chấm ban đầu khiến H2 không bao giờ sai được. Người review khi đó chỉ thấy kết quả chạy thử trên 200 câu để kiểm tra code. H1, H3, H4 giữ nguyên.

### B4.3 Kết quả 1: cosine nền — không gian vector bị "ép" đến đâu

| Model | Cosine nền (2 câu ngẫu nhiên) |
|---|---:|
| SimCSE-BERT gốc | **0,32** |
| DiffCSE-BERT công khai | 0,63 |
| DiffCSE-BERT nhóm | 0,65 |
| SimCSE-RoBERTa gốc | **0,33** |
| DiffCSE-RoBERTa công khai | 0,74 |
| DiffCSE-RoBERTa nhóm | 0,76 |
| DiffCSE-BERT / RoBERTa, cấu hình transfer (4 model) | 0,66–0,78 |

**Đọc bảng:**
- Với SimCSE gốc, hai câu ngẫu nhiên có cosine khoảng 0,32. Với mọi bản DiffCSE (công khai hay nhóm train), con số này gấp đôi (0,63–0,78). Đây là hiện tượng không gian bị "ép" mà bài báo tự nhận (A7.4, C4).
- **Hệ quả:** cosine của hai loại model **không cùng thang**. Cùng giá trị cosine 0,9, với SimCSE gốc là "rất giống", với DiffCSE có thể chỉ là "hơi liên quan". Vì vậy để so độ nhạy, nhóm phải trừ cosine nền (thước đo 2) hoặc dùng AUC (thước đo 3).
- Giới hạn: DiffCSE khác SimCSE gốc ở cả bài tập phụ lẫn công thức train (MLP có BatchNorm, learning rate, số epoch), nên bảng này chưa cho biết hiện tượng "ép" do phần nào gây ra.

### B4.4 Kết quả 2: độ nhạy với từng kiểu sửa

Độ nhạy (0 = câu sửa giống hệt câu gốc, 1 = xa như câu ngẫu nhiên). Mọi khoảng tin cậy rộng khoảng ±0,005, nên chênh lệch từ 0,01 trở lên là rõ ràng.

| Model | Đối chứng | Thay 1 từ MLM | Thay 3 từ MLM | Thay 1 từ ngẫu nhiên | Đổi chỗ 2 từ | Xoá 1 từ | Phủ định |
|---|---:|---:|---:|---:|---:|---:|---:|
| SimCSE-BERT gốc | 0,014 | **0,085** | **0,262** | 0,156 | **0,084** | 0,068 | **0,120** |
| DiffCSE-BERT công khai | 0,017 | 0,074 | 0,234 | 0,149 | 0,052 | 0,054 | 0,062 |
| DiffCSE-BERT nhóm | 0,019 | 0,073 | 0,233 | 0,149 | 0,063 | 0,056 | 0,072 |
| SimCSE-RoBERTa gốc | 0,010 | **0,097** | **0,287** | 0,159 | 0,049 | 0,064 | 0,059 |
| DiffCSE-RoBERTa công khai | 0,006 | 0,084 | 0,256 | 0,128 | 0,050 | 0,057 | **0,087** |
| DiffCSE-RoBERTa nhóm | 0,007 | 0,081 | 0,247 | 0,121 | 0,039 | 0,054 | 0,057 |

Hiệu DiffCSE công khai − SimCSE gốc về độ nhạy (✱ = khoảng tin cậy không chứa 0). **Dương** nghĩa là DiffCSE nhạy hơn:

| Cặp | Thay 1 từ | Thay 2 từ | Thay 3 từ | Đổi chỗ | Phủ định | AUC tách nghĩa, thay 1 từ |
|---|---|---|---|---|---|---|
| BERT | −0,011 ✱ | −0,020 ✱ | −0,028 ✱ | −0,032 ✱ | **−0,057 ✱** | −0,055 ✱ |
| RoBERTa | −0,013 ✱ | −0,023 ✱ | −0,031 ✱ | 0,000 | +0,028 ✱ | +0,042 ✱ |

**Đọc bảng:**
- **H3 đúng ở mọi model** (kiểm tra code): thay 1 → 2 → 3 từ thì độ nhạy tăng đều, mỗi bước khoảng +0,08 đến +0,09.
- **H1 sai: DiffCSE không nhạy hơn SimCSE với kiểu "thay từ" mà nó được train.**
  - Với **BERT**, DiffCSE còn **kém nhạy hơn** SimCSE gốc ở cả ba mức, theo cả độ nhạy lẫn AUC. Kết luận tính tự động: "không được ủng hộ".
  - Với **RoBERTa**, độ nhạy nói DiffCSE kém nhạy hơn, còn AUC nói DiffCSE tách nghĩa tốt hơn. Hai thước đo ngược chiều nên kết luận là "không kết luận".
  - Bảng độ nhạy ở trên cho thấy DiffCSE nhóm train cũng vậy: với mọi mức thay từ, nó dịch chuyển **ít hơn** SimCSE gốc (ví dụ thay 1 từ: 0,073 so với 0,085 ở BERT; 0,081 so với 0,097 ở RoBERTa).
  - Ghi chú: thiết kế khóa trước của thí nghiệm còn có hai cặp dùng SimCSE do nhóm train cùng công thức làm mốc; hai cặp này cho cùng kết luận (BERT: không được ủng hộ; RoBERTa: không kết luận). Tổng: H1 không được ủng hộ ở cặp nào.
- **H2 không áp dụng được:** H2 hỏi "lợi thế có mất đi với đổi chỗ / phủ định không", nhưng không có lợi thế nào ở bước H1 để mà mất.
- **Bản công khai BERT: DiffCSE kém nhạy hơn hẳn với phủ định và đổi chỗ.** Thêm "not" vào câu chỉ đẩy vector DiffCSE-BERT công khai đi 0,062, bằng **một nửa** SimCSE (0,120). Nhìn cosine thô: "a person is on a baseball team" và "a person is **not** on a baseball team" có cosine trung bình (trên mọi câu phủ định) 0,977 với DiffCSE, 0,919 với SimCSE. Đây là bằng chứng trực tiếp cho các lỗi "phủ định" và "đổi vai" ở mục C6.

### B4.5 Kết quả 3: λ lớn hơn (cấu hình transfer) làm vector nhạy với **hình thức** hơn là với **nghĩa**

Hiệu "DiffCSE cấu hình transfer (λ = 0,05) − DiffCSE cấu hình STS (λ = 0,005)" về độ nhạy:

| Cặp | Đối chứng (chỉ đổi dấu chấm) | Thay 1 từ | Đổi chỗ | Phủ định | AUC tách nghĩa, thay 1 từ |
|---|---|---|---|---|---|
| BERT công khai | **+0,019 ✱** | +0,003 ✱ | **+0,057 ✱** | **+0,050 ✱** | **−0,147 ✱** |
| BERT nhóm (D03 so với A05) | **+0,011 ✱** | +0,003 ✱ | **+0,037 ✱** | **+0,026 ✱** | **−0,079 ✱** |
| RoBERTa công khai | +0,004 ✱ | +0,002 ✱ | +0,009 ✱ | −0,032 ✱ | −0,055 ✱ |
| RoBERTa nhóm (D04 so với D02) | +0,003 ✱ | +0,002 ✱ | +0,008 ✱ | 0,000 | −0,030 ✱ |

**Đọc bảng:**
- **H4 "không kết luận" ở cả 4 cặp:** độ nhạy với "thay từ" tăng rất ít (+0,002 đến +0,003), nhưng AUC tách nghĩa lại **giảm**.
- Lý do AUC giảm nằm ở cột **đối chứng**: với BERT, model λ lớn bị dịch chuyển khi chỉ **bỏ một dấu chấm** gấp đôi model λ nhỏ (0,036 so với 0,017 ở bản công khai; 0,030 so với 0,019 ở bản nhóm). Nó cũng nhạy hơn nhiều với đổi chỗ (+0,057) và phủ định (+0,050).
- **Bản nhóm lặp lại đúng chiều của bản công khai** ở BERT. Đây là một trong số ít hiện tượng mà lần train của nhóm khớp với model tác giả, nên khá đáng tin.
- **Nghĩa là:** tăng trọng số bài tập phát hiện từ bị thay làm vector câu mang **nhiều thông tin về hình thức bề mặt** hơn (dấu câu, thứ tự từ, từng từ cụ thể), chứ không làm nó nhạy riêng với **nghĩa**. Với BERT, hiệu ứng này rõ; với RoBERTa thì yếu hơn nhiều.

### B4.6 Kết quả 4: thay bằng từ "hợp lý" và thay bằng từ "vô nghĩa"

Hai kiểu "thay 1 từ MLM" và "thay 1 từ ngẫu nhiên" sửa **đúng cùng một vị trí** trong câu. Khác nhau duy nhất là từ mới **hợp lý** (do DistilBERT chọn, giống lúc DiffCSE train) hay **vô nghĩa** (từ bất kỳ). Tỉ số "vector dịch chuyển khi thay từ hợp lý / khi thay từ vô nghĩa" không cần cosine nền, nên so được thẳng giữa các model. Tỉ số **nhỏ hơn 1** nghĩa là từ hợp lý làm vector đổi ít hơn từ vô nghĩa.

| Model | Tỉ số | Model | Tỉ số |
|---|---:|---|---:|
| SimCSE-BERT gốc | 0,55 | SimCSE-RoBERTa gốc | 0,61 |
| DiffCSE-BERT công khai | 0,50 | DiffCSE-RoBERTa công khai | 0,66 |
| DiffCSE-BERT nhóm | 0,49 | DiffCSE-RoBERTa nhóm | 0,67 |
| DiffCSE-BERT λ lớn (công khai / nhóm) | 0,47 / 0,47 | DiffCSE-RoBERTa λ lớn (công khai / nhóm) | 0,68 / 0,67 |

**Đọc bảng:**
- Mọi model đều "dễ dãi" hơn với từ hợp lý: thay bằng từ hợp lý chỉ làm vector đổi khoảng một nửa đến hai phần ba so với từ vô nghĩa. Điều này hợp lý: từ do DistilBERT chọn thường cùng loại, cùng chủ đề với từ gốc.
- **Với BERT, DiffCSE còn dễ dãi hơn SimCSE gốc** (0,49–0,50 so với 0,55; khác biệt của cặp công khai có ✱), và λ càng lớn càng dễ dãi (0,47). Đây là chiều **ngược** với trực giác "DiffCSE được train để nhận ra từ bị thay nên sẽ nhạy với đúng loại từ đó".
- Với RoBERTa thì chiều ngược lại (DiffCSE kém dễ dãi hơn). Nhưng có một điểm yếu: DiffCSE-RoBERTa lúc train dùng generator **DistilRoBERTa**, còn thí nghiệm dùng DistilBERT cho mọi model. Vì vậy kết quả BERT (dùng **đúng** generator lúc train) đáng tin hơn.

### B4.7 Kết quả 5: các cặp câu STS-B **chỉ khác nhau đúng 1 từ**

Nhóm lọc trong STS-B test các cặp câu có cùng số từ và chỉ khác nhau đúng **một từ thay thế**. Có **53 cặp**, ví dụ "a man is playing the **drums**" và "a man is playing the **guitar**" (người chấm: 2,2/5). Spearman trên 53 cặp này dùng lại cosine đã lưu ở B2, không chạy lại model:

| Cặp | SimCSE | DiffCSE | DiffCSE − SimCSE |
|---|---:|---:|---|
| BERT công khai | 79,89 | 85,81 | **+5,92 ✱** [0,85; 12,79] |
| BERT nhóm (DiffCSE nhóm vs SimCSE gốc) | 79,89 | 85,48 | +5,59 (chưa tính khoảng tin cậy) |
| RoBERTa công khai | 90,74 | 89,08 | −1,65 [−6,22; 2,02] |
| RoBERTa nhóm (DiffCSE nhóm vs SimCSE gốc) | 90,74 | 86,79 | −3,95 (chưa tính khoảng tin cậy) |

**Đọc bảng:**
- Chỉ 53 cặp nên khoảng tin cậy rất rộng (khoảng ±6 điểm). Đây là kết quả **yếu**, chỉ để tham khảo.
- Với BERT, cả DiffCSE công khai lẫn DiffCSE nhóm train đều hơn SimCSE gốc khoảng 6 điểm ở loại cặp này. Nhưng DiffCSE hơn bằng cách **xếp thứ tự tốt hơn**, không phải bằng cách "đẩy xa" câu khác nghĩa. Với cặp "drums / guitar" (2,2 điểm), DiffCSE công khai cho cosine **0,88**, còn **cao hơn** SimCSE gốc (0,75). DiffCSE cho mọi cặp cosine cao hơn, nhưng thứ tự giữa các cặp khớp với người chấm hơn.
- Với RoBERTa, DiffCSE không có lợi thế nào ở loại cặp này.
- Có thêm 14 cặp khác nhau bằng cách thêm hoặc bớt 1 từ. 13/14 cặp được chấm ≥ 4 điểm, quá ít và quá đều nên **không ước lượng được**.

### B4.8 Tóm tắt thí nghiệm thêm

| Giả thuyết | Kết quả |
|---|---|
| H1: DiffCSE nhạy hơn SimCSE với "thay từ" | **Sai** ở BERT, **không kết luận** ở RoBERTa |
| H2: lợi thế mất đi với đổi chỗ / phủ định | Không áp dụng (không có lợi thế ở H1) |
| H3 (kiểm tra code): thay càng nhiều càng nhạy | Đúng ở mọi model |
| H4: λ lớn hơn thì nhạy hơn với "thay từ" | **Không kết luận** (0/4): nhạy hơn với *mọi thứ*, kể cả đổi dấu chấm |

Không áp hiệu chỉnh cho việc so nhiều lần. Kết luận là theo từng cặp model, mang tính mô tả. Phần C9 giải thích **vì sao** kết quả như vậy.

---

# Phần C: Phân tích vì sao

## C1. Khoảng cách giữa DiffCSE và SimCSE là thật hay do may rủi?

**Câu hỏi.** Bài báo nói DiffCSE hơn SimCSE 2,24 điểm. Nhưng bài báo chỉ train mỗi model **một lần**. Nhóm cũng train DiffCSE một lần. Liệu 2,24 điểm có phải do may rủi của lần train?

**Bằng chứng nhóm có.**
- **A7.2 và bảng B3:** so với cùng một SimCSE gốc, DiffCSE-BERT công khai hơn 2,24 điểm (STS trung bình) còn DiffCSE-BERT nhóm train chỉ hơn 1,20 điểm. Với RoBERTa: DiffCSE công khai hơn 1,64 điểm, DiffCSE nhóm train lại thua 0,59 điểm. Cùng phương pháp, cùng công thức, chỉ khác lần train, mà lợi thế co lại một nửa hoặc mất hẳn.
- **Ablation (A7.3):** đổi λ hay tỉ lệ che chỉ một chút là STS-B dev đã nhảy lên xuống 1–2 điểm không theo quy luật. **Mức "nhiễu" giữa các lần train cỡ 1–2 điểm, ngang với lợi thế mà bài báo báo cáo.**
- **Mốc SimCSE gốc dùng công thức train khác:** SimCSE gốc không có BatchNorm và dùng learning rate khác DiffCSE. Ablation A7.3c cho thấy riêng BatchNorm đã giúp SimCSE thêm 0,75 điểm (bài báo) đến 1,94 điểm (nhóm) trên STS-B dev. Vì vậy một phần lợi thế của DiffCSE so với SimCSE gốc có thể đến từ công thức train chứ không riêng bài tập phụ.

**Diễn giải (giả thuyết):**
- Model tác giả công bố nhiều khả năng là một lần train "tốt".
- Lần train của nhóm là một lần ngẫu nhiên.
- Môi trường khác chỉ một phần: DiffCSE-BERT của nhóm được train trên **đúng loại card của bài báo** (RTX 2080 Ti) mà vẫn thấp hơn bài báo, nên khác card khó là nguyên nhân chính. Hai model RoBERTa của nhóm train trên RTX 8000; train fp16 có thể cho kết quả hơi khác giữa các loại card, nhưng chưa được kiểm chứng riêng.

**Kết luận an toàn.**
- **Đúng:** "Model DiffCSE tác giả công bố tốt hơn model SimCSE công bố khoảng 2 điểm." Và "DiffCSE-BERT nhóm train lại cũng tốt hơn SimCSE gốc, nhưng ít hơn (khoảng 1 điểm)."
- **Chưa đủ bằng chứng:** "Phương pháp DiffCSE tốt hơn phương pháp SimCSE." Muốn khẳng định cần train mỗi phương pháp nhiều lần (nhiều seed), cùng công thức, rồi so trung bình. Cả bài báo lẫn nhóm đều chưa làm.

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

So **DiffCSE-BERT nhóm train với SimCSE gốc** trên cùng ba nhóm: +2,91 [−0,01; +6,11] / **+3,92 ✱** [+0,05; +7,64] / **+4,73 ✱** [+1,30; +8,37]. Với RoBERTa (DiffCSE nhóm train so với SimCSE gốc): **−3,04 ✱** / −1,09 / −1,26.

**Kết quả nói gì.**
- **Cặp trùng nhiều từ khó hơn hẳn cặp trùng ít:** ở nhóm trùng vừa và trùng nhiều, mọi model chỉ đạt khoảng 60–73, so với 76–80 ở nhóm trùng ít. (Phần lớn model thấp nhất ở nhóm trùng vừa, số còn lại ở nhóm trùng nhiều.) Hai câu nhìn gần giống nhau, chỉ khác một hai từ quyết định nghĩa, ví dụ "higher" với "lower", hay "friday" với "wednesday". Model dễ bị chữ giống nhau đánh lừa.
- **DiffCSE công khai hơn SimCSE rõ nhất ở đúng nhóm khó này** (+8,15 điểm), và lợi thế tăng dần từ nhóm trùng ít sang trùng nhiều. Thoạt nhìn điều này **khớp với lập luận của bài báo**: bài tập "đoán từ bị thay" dạy model chú ý tới những từ khác nhau. Nhưng thí nghiệm B4 cho thấy cùng model này lại **kém nhạy** hơn SimCSE khi một từ bị thay. Lợi thế ở đây đến từ **xếp thứ tự** các cặp tốt hơn, không phải từ việc đẩy câu khác nghĩa ra xa (C9, Insight 3).
- **DiffCSE-BERT nhóm train cũng có cùng xu hướng:** lợi thế so với SimCSE gốc tăng dần từ +2,91 (trùng ít) lên +4,73 (trùng nhiều), dù nhỏ hơn bản công khai. Với RoBERTa thì không có xu hướng này (DiffCSE nhóm train thua ở cả ba nhóm).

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
| SimCSE-BERT gốc | 52,52 | 0,975 | 0,969 | 0,006 |
| DiffCSE-BERT công khai | 50,84 | 0,991 | 0,989 | 0,002 |
| DiffCSE-BERT nhóm | 49,28 | 0,991 | 0,989 | 0,001 |

**Đọc bảng:**
- **Gần như không phân biệt được:** cosine của cặp cùng nghĩa chỉ cao hơn cặp khác nghĩa **0,001–0,006**, tức model gần như không phân biệt được hai loại.
- **DiffCSE dồn cosine sát 1 hơn SimCSE gốc:** 0,99 (cả bản công khai lẫn bản nhóm) so với 0,97. Đây là hiện tượng "không gian bị ép" (A7.4, B4.3). Khi mọi cặp đều dồn sát 1,0 thì khoảng trống để phân biệt càng hẹp.
- SimCSE gốc có AP cao nhất (52,52), và cả hai bản DiffCSE đều thấp hơn nó.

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
- **DiffCSE-BERT nhóm so với SimCSE gốc:** cũng sai phần lớn cùng chỗ. Trong 50 cặp DiffCSE nhóm sai nặng nhất, SimCSE gốc cũng sai rõ ở 37/50 cặp (STS-B), 34/50 (STS22) và 49–50/50 (tiếng Việt). Trên STS-B chỉ có 3 cặp DiffCSE nhóm đúng rõ còn SimCSE gốc sai rõ, và 7 cặp theo chiều ngược lại.
- **Kết luận:** **hai phương pháp phần lớn sai cùng chỗ**, rõ nhất ở STS-B. Chúng có cùng điểm yếu, vì dùng chung encoder, chung dữ liệu và chung phần contrastive.

### STS-B test (bộ chuẩn tiếng Anh)

| Cặp câu | Người chấm | DiffCSE | SimCSE | Kiểu lỗi |
|---|---|---|---|---|
| "kl shares **higher** at **mid-afternoon**" / "kl shares **lower** at **mid-morning**" | 1,6/5 (0,29) | cosine 0,964 (0,91) | 0,928 (0,90) | Từ trái nghĩa trong cùng khung câu |
| "china stocks close **lower** on **friday**" / "china stocks close **higher** on **wednesday**" (DiffCSE nhóm, SimCSE gốc) | 1,8/5 (0,31) | 0,968 (0,92) | 0,932 (0,92) | Như trên |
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
| Bài về danh hài Tim Brooke-Taylor qua đời / "**Too Many Requests** Being an automatic bot…" (DiffCSE nhóm, SimCSE gốc) | 4,0/4 (0,82) | 0,720 (0,04) | 0,407 (0,06) | **Lỗi của dữ liệu** |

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
| Các thí nghiệm λ, tỉ lệ che, generator không có xu hướng rõ | Chênh lệch giữa các cấu hình (1–2 điểm) ngang với mức dao động của một lần train. |
| Bỏ phần contrastive: nhóm 30,91 so với bài báo 54,48 | Nhóm giữ λ = 0,005 khi bỏ contrastive, bài báo không nói. Điểm cao nhất của nhóm nằm ngay ở lần đo đầu tiên, rồi giảm dần trong suốt quá trình train. |
| Alignment/uniformity của SimCSE khác bài báo | Không rõ bài báo dùng bản SimCSE nào. Với DiffCSE thì khớp. |

**Điểm mạnh của phần tái lập:** đo lại model công bố trên STS và transfer **khớp bài báo tới 0,01 điểm** (A7.1). Vì vậy khác biệt ở các bảng STS/transfer đến từ **bước train**, không phải từ cách đo. (Riêng alignment/uniformity của SimCSE thì lệch bài báo, xem bảng trên.)

## C8. Tổng kết: vì sao kết quả khác nhau

1. **Do lần train, không hẳn do phương pháp.** So với cùng SimCSE gốc, DiffCSE-BERT tác giả công bố hơn 2,24 điểm, còn DiffCSE-BERT nhóm train lại theo đúng công thức chỉ hơn 1,20 điểm; với RoBERTa, bản nhóm còn thua 0,59 điểm. Dao động giữa các lần train cũng cỡ 1–2 điểm. Cần train nhiều lần mới kết luận được về phương pháp.
2. **Do loại khác biệt giữa hai câu.** DiffCSE được dạy phát hiện **từ bị thay**. Model công khai xếp hạng tốt hơn khi hai câu khác nhau đúng kiểu đó (nhóm câu trùng nhiều từ trên STS-B: +8,15; "baseball" và "basketball"). Nó **không** giỏi hơn với **đổi chỗ / đổi vai** (PAWS, "người chở chó"), **phủ định** hay **từ trái nghĩa**, vì những kiểu này không có lúc train. Đo trực tiếp (B4): DiffCSE-BERT công khai chỉ dịch chuyển bằng **một nửa** SimCSE khi câu bị thêm "not".
3. **Do độ dài và chủ đề.** Model chỉ học câu Wikipedia ngắn (≤ 32 token). Bài báo dài (STS22, trung vị 591 token) và văn bản y sinh (BIOSSES) làm khó mọi model như nhau.
4. **Do ngôn ngữ và cách cắt chữ.** Trên tiếng Việt, tokenizer tiếng Anh xóa dấu hoặc băm nát từ. Khác biệt do model nền (khoảng 4–9 điểm) lớn hơn nhiều so với khác biệt giữa hai phương pháp (dưới 2 điểm).
5. **Do chính dữ liệu đánh giá.** Một phần lỗi "nặng nhất" là lỗi của dữ liệu: trang web hỏng trong STS22, nhãn mâu thuẫn trong PAWS, câu dịch sai trong ViSTS. Khi so điểm trên bộ mới phải xem cả chất lượng bộ đó.
6. **Do cách DiffCSE được thiết kế (C9).** Bài tập phụ chỉ bắt vector câu *chứa* thông tin về từng từ, không bắt câu bị sửa phải có vector *xa* hơn. Vì vậy, đo bằng cosine, DiffCSE không nhạy hơn SimCSE.

**Một câu để nhớ:** *DiffCSE được thiết kế để vector câu "biết" từ nào trong câu bị thay. Nhưng "biết" không có nghĩa là vector dịch chuyển nhiều hơn khi câu đổi nghĩa (C9). Và thế giới còn nhiều cách khác để làm đổi nghĩa một câu (đổi chỗ, phủ định, nói dài, nói bằng ngôn ngữ khác); với những cách đó DiffCSE không hơn SimCSE.*

## C9. Phân tích sâu: bài tập phụ của DiffCSE thật ra dạy vector câu điều gì?

Mục này dùng kết quả thí nghiệm "sửa câu có kiểm soát" (B4) và đọc kỹ code DiffCSE để trả lời câu hỏi gốc: **vì sao DiffCSE không "nhạy với thay đổi nhỏ" như bài báo mô tả?** Mỗi insight ghi rõ đâu là số đo được, đâu là giải thích (giả thuyết).

### Insight 1: "Biết" khác "dịch chuyển" — loss của DiffCSE không đòi hỏi vector câu phải nhạy

**Bài tập phụ được nối vào model thế nào** (đọc trực tiếp code `models.py` của tác giả):
1. Câu gốc x đi qua encoder, cho ra vector câu h(x).
2. Generator (DistilBERT, đóng băng) che khoảng 30% token và điền token khác, tạo câu x″.
3. **Discriminator là một BERT riêng** (`self.discriminator = BertModel(...)`), không phải encoder. Nó đọc **x″** cùng với **h(x)** (đặt vào vị trí [CLS]) rồi đoán từng token của x″ có bị thay không.
4. Loss tổng = loss contrastive + λ × loss phát hiện, với λ = 0,005.

**Điểm mấu chốt:** câu bị sửa x″ **không bao giờ đi qua encoder**. Không có số hạng nào trong loss so sánh h(x) với h(x″). Bài tập phụ chỉ đòi hỏi h(x) **chứa đủ thông tin** về câu gốc để discriminator, khi nhìn x″, nhận ra chỗ nào khác. Nói cách khác:
- DiffCSE dạy vector câu **"biết"** câu gốc có những từ gì (một yêu cầu về **thông tin**).
- DiffCSE **không** dạy rằng câu bị thay từ phải có vector **cách xa** câu gốc (một yêu cầu về **hình học**).

Bài báo dùng chữ "equivariant" (nhạy) theo nghĩa thứ nhất. Nhưng mọi bài đánh giá (STS, PAWS, tìm kiếm) chỉ dùng **cosine**, tức là nghĩa thứ hai. Thí nghiệm B4 đo đúng nghĩa thứ hai và thấy H1 sai: thông tin "có trong" vector không tự động biến thành khoảng cách cosine.

**Cộng thêm hai lực kéo về phía "không nhạy":**
- Phần contrastive (chung với SimCSE) kéo hai bản nhiễu của cùng một câu lại sát nhau.
- λ = 0,005 rất nhỏ. Khi bỏ hẳn phần contrastive, model sụp còn 30,91 (A7.3), cho thấy bài tập phụ một mình không tạo được vector câu tốt. Nó chỉ là một lực đẩy phụ.

**Bằng chứng ủng hộ:** DiffCSE-BERT công khai **kém nhạy hơn** SimCSE gốc với chính kiểu "thay 1 từ MLM" mà nó được train (−0,011, B4.4); DiffCSE nhóm train cũng vậy (0,073 so với 0,085). Bài tập phụ không làm vector dịch chuyển nhiều hơn khi câu bị thay từ.

### Insight 2: Cosine của SimCSE gốc và DiffCSE không cùng thang

- Hai câu ngẫu nhiên có cosine khoảng **0,32** với SimCSE gốc, nhưng **0,63–0,76** với DiffCSE (cả bản công khai lẫn bản nhóm, B4.3). Đây là hiện tượng không gian bị "ép" mà bài báo tự nhận (A7.4, C4).
- DiffCSE khác SimCSE gốc ở cả bài tập phụ lẫn công thức train (BatchNorm, learning rate), nên thí nghiệm này chưa cho biết hiện tượng "ép" do phần nào gây ra.
- **Hệ quả thực tế:** cosine của các model này **không so được với nhau**. Với SimCSE gốc, cosine 0,9 là "rất giống". Với DiffCSE, 0,9 có thể chỉ là "hơi liên quan" (ví dụ "drums / guitar" được 0,88 với DiffCSE-BERT công khai). Ai dùng ngưỡng cosine cố định (lọc trùng lặp, tìm câu giống) phải chỉnh lại ngưỡng khi đổi model. Muốn so độ nhạy giữa các model thì phải trừ cosine nền như B4 đã làm.

### Insight 3: DiffCSE công khai mạnh trên STS nhờ **xếp thứ tự**, không nhờ **nhạy hơn**

- DiffCSE-BERT công khai thắng SimCSE công khai trên STS-B (+3,74), nhất là ở cặp trùng nhiều từ (+8,15, C2) và cặp khác đúng 1 từ (+5,92, B4.7).
- Nhưng cùng model đó lại **kém nhạy hơn** với mọi kiểu sửa (B4.4), và cho cặp "drums / guitar" cosine cao hơn SimCSE.
- **Giải thích:** Spearman chỉ chấm **thứ tự**. DiffCSE cho mọi cặp cosine cao hơn, nhưng **thứ tự** giữa các cặp khớp người chấm hơn (trên toàn bộ 53 cặp, không phải ở từng cặp riêng lẻ). Đây là ưu điểm về **xếp hạng tương đối** giữa các cặp, không phải về **phát hiện khác biệt** như tên phương pháp gợi ý.
- DiffCSE-BERT nhóm train cũng cho xu hướng này so với SimCSE gốc (C2: +4,73 ở cặp trùng nhiều từ; B4.7: +5,59 ở cặp khác đúng 1 từ), dù lợi thế tổng trên STS nhỏ hơn bản công khai (C1). Với RoBERTa thì không thấy ưu điểm này.

### Insight 4: Điểm mù phủ định và đổi chỗ được giải thích trực tiếp

- Thêm "not" chỉ đẩy vector DiffCSE-BERT công khai đi **một nửa** so với SimCSE (0,062 so với 0,120). Đổi chỗ 2 từ: 0,052 so với 0,084.
- Đây là bằng chứng đo được cho các lỗi ở C6: "người chở chó / chó chở người" có cosine 0,99, "phải / không bắt buộc" bị coi là giống, PAWS gần như đoán bừa.
- Một ví dụ thật trong STS-B test (B4.7): "you should do it" và "you should **never** do it", người chấm cho **1/5** (gần như ngược nghĩa). SimCSE-BERT công khai cho cosine 0,72, DiffCSE-BERT công khai cho **0,92**, tức gần như coi là cùng nghĩa.
- **Vì sao:** generator chỉ thay từ **tại chỗ**; nó không bao giờ đổi thứ tự hay chèn "not". Hơn nữa, theo Insight 1, kể cả với kiểu "thay từ", vector cũng không bị ép phải dịch chuyển. Không có gì trong quá trình train buộc model phải tách "A làm B" khỏi "A không làm B".
- **Lưu ý:** ở RoBERTa công khai thì ngược lại, DiffCSE nhạy với phủ định **hơn** SimCSE (+0,028). Vậy kết luận "DiffCSE kém với phủ định" đúng với BERT, không đúng chung cho phương pháp.

### Insight 5: λ lớn làm vector giữ nhiều "hình thức" hơn — giải thích vì sao có hai cấu hình

- Bài báo dùng hai cấu hình: λ = 0,005 cho STS và λ = 0,05 cho transfer (phân loại câu), nhưng không phân tích cơ chế vì sao mỗi cấu hình hợp với một loại bài toán.
- B4.5 cho thấy với BERT, λ lớn làm vector **nhạy hơn với mọi thứ bề mặt**: dấu chấm (gấp đôi), thứ tự từ, từ phủ định. Nhưng khả năng **tách** "đổi nghĩa" khỏi "chỉ đổi dấu chấm" lại giảm (AUC −0,147).
- **Giải thích (giả thuyết, khớp với số):**
  - Bài tập phụ buộc vector câu chứa nhiều thông tin về **từng token**. λ càng lớn thì vector càng giống một bản "tóm tắt chi tiết bề mặt" của câu.
  - Với **bài toán phân loại** (transfer), một bộ phân loại tuyến tính được học **trên** vector câu. Nó tự chọn được chi tiết nào có ích, nên nhiều thông tin hơn là có lợi.
  - Với **STS**, không có gì được học thêm: cosine dùng **mọi** chiều như nhau, nên chi tiết bề mặt (như dấu chấm) trở thành nhiễu.
  - Vì vậy λ lớn tốt cho transfer, λ nhỏ tốt cho STS, đúng như hai cấu hình của bài báo.
- **Bản nhóm lặp lại đúng hiện tượng này** (D03 so với A05), nên đây là phát hiện khá chắc.

### Insight 6: Đẩy hẳn câu bị sửa ra xa thì sao? — các thí nghiệm "câu âm" xác nhận DiffCSE chọn cách mềm là đúng

Nếu muốn vector **dịch chuyển** khi câu bị sửa, cách trực tiếp nhất là dùng câu bị sửa làm **câu âm** trong contrastive, tức bắt model đẩy nó ra xa. Nhóm đã chạy đúng thí nghiệm này (Bảng 15 của bài báo, SimCSE không BatchNorm, đo trên STS-B dev; mốc SimCSE không thêm gì: bài báo 81,47, nhóm 82,20):

| Thêm câu âm kiểu | Bài báo | Nhóm |
|---|---:|---:|
| Thay 15% từ (MLM) | 83,02 | 71,30 |
| Chèn 15% từ | 55,65 | 38,24 |
| Xoá 15% từ | 55,13 | 51,83 |

- Với chèn và xoá, bài báo và nhóm cùng thấy model **sụp mạnh**. Đa số câu bị chèn hay xoá vài từ vẫn **giữ nghĩa**, nên ép chúng ra xa là dạy sai.
- Với thay từ MLM, bài báo thấy tăng nhẹ, còn nhóm thấy giảm 10,9 điểm. Hai bên lệch nhau, nên chưa kết luận được cho kiểu này.
- **Ý nghĩa:** "đẩy câu bị sửa ra xa" là con dao hai lưỡi, vì máy không biết lần sửa nào đổi nghĩa. DiffCSE né vấn đề này bằng cách chỉ yêu cầu vector **biết** chỗ sửa (Insight 1). Cái giá phải trả là vector cũng không thật sự nhạy hơn.

### Bài học rút ra

1. **Muốn kiểm tra một phương pháp "học được gì" thì phải đo trực tiếp,** bằng dữ liệu có kiểm soát như B4, chứ không chỉ nhìn điểm tổng. Tên gọi và trực giác ("nhạy với thay đổi") có thể không khớp với hình học thật của vector.
2. **So sánh phải ghi rõ hai model khác nhau ở những gì.** DiffCSE và SimCSE gốc khác nhau ở cả bài tập phụ lẫn công thức train (BatchNorm, learning rate), và mỗi model chỉ được train một lần. Vì vậy chênh lệch điểm giữa hai model chưa thể gán hết cho ý tưởng chính của DiffCSE.
3. **Cosine không có thang chung giữa các model.** Muốn so độ nhạy giữa các model phải trừ cosine nền, hoặc dùng thước đo theo thứ tự (AUC, Spearman).
4. **Hướng cải tiến gợi ý:** thêm vào bài tập phụ các kiểu biến đổi mà DiffCSE đang mù (đổi chỗ, phủ định), nhưng dưới dạng "phát hiện" như DiffCSE chứ không phải "đẩy ra xa" (Insight 6). Kèm theo đó là một số hạng nhỏ yêu cầu h(x″) khác h(x), để thông tin thật sự hiện ra ở cosine. Đây là giả thuyết, nhóm chưa kiểm chứng.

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
| So DiffCSE nhóm với SimCSE gốc (ghép cặp, độ trùng từ, failure cases) | `experiments/2026-12-11-ANA2-ours-diffcse-vs-public-simcse/` |
| Tìm kiếm, alignment/uniformity | `experiments/2026-11-30-A15-public-analysis/`, `experiments/2026-12-01-A15-ours-analysis/` |
| Thí nghiệm "sửa câu có kiểm soát" và cặp STS-B khác 1 từ (B4) | `experiments/2026-12-09-PRB-perturbation-probe/` (`summary.md`, `results.json`, `part2_one_edit.json`, `perturbations.jsonl`) |
| Thêm câu âm (C9, Insight 6) | `experiments/2026-11-30-B07-simcse-nobatchnorm-1m-seed42/`, `experiments/2026-12-03-C10-simcse-neg-mlm15-1m-seed42/`, `experiments/2026-12-04-C11-simcse-neg-insert15-1m-seed42/`, `experiments/2026-12-04-C12-simcse-neg-delete15-1m-seed42/` |
