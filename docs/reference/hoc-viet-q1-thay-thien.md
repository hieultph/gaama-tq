# Học viết bài Q1 theo cách của thầy Huỳnh Thế Thiện

Dec 17, 2026 · @Andrew

## Trước khi đọc: thầy nói với em của những năm đầu

Em à, viết bài Q1 không cần văn hay. Cần một cái khung chắc, lặp lại được, và số liệu nói thay mình.

Thầy đã viết theo đúng một khuôn đó qua nhiều bài. Đọc 4 bài dưới đây, em sẽ thấy câu mở, cách nêu khoảng trống, cách khoe số liệu gần như giống nhau. Đó không phải lười, đó là kỷ luật.

Tài liệu này bóc từng phần ra cho em: thầy viết gì, theo thứ tự nào, bằng câu nào. Em đọc xong thì lấy bài của em ra, đặt cạnh, sửa từng phần theo.

### Bốn bài dùng làm mẫu

| Mã gọi trong tài liệu | Bài | Loại | Độ dài |
| --- | --- | --- | --- |
| HBSeNet | HBSeNet: A Hybrid Bilateral Network for Accurate Semantic Segmentation of Remote Sensing Images, IEEE JSTARS 17 (2024) | Bài kỹ thuật đầy đủ | 15 trang, 56 tài liệu tham khảo |
| CosPoint | CosPoint Transformer: Enhancing 3-D Semantic Segmentation With Cosine Similarity Attention and Cross-Attention, IEEE JSTARS 18 (2025) | Bài kỹ thuật đầy đủ | 19 trang, 44 tài liệu |
| ICT | A lightweight-to-diffusion framework for semantic image communications, ICT Express 12 (2026) | Bài ngắn dạng thư | 5 trang, 17 tài liệu |
| Blockchain | Blockchain for the metaverse: A Review, Future Generation Computer Systems 143 (2023) | Bài tổng quan | 19 trang, 116 tài liệu |

### Cách đọc tài liệu này

- Câu trích để nguyên tiếng Anh, có ghi tên bài ở đầu. Đó là câu thật trong bài, không phải câu thầy bịa ra cho đẹp.
- **Mẫu câu** là khung rút ra từ câu trích. Chỗ em tự điền được đặt trong ngoặc vuông, ví dụ \[tên mô hình\].
- Dòng nào ghi **Nhận định** là suy luận của Claude khi đọc 4 bài, không phải điều bài báo nói thẳng. Em cân nhắc trước khi làm theo.
- Cuối tài liệu có bảng kiểm. Trước khi nộp bài, em đánh dấu từng dòng.

## Bức tranh chung: bộ khung và tỷ lệ độ dài

Hai bài JSTARS đi đúng một bộ khung năm phần. Em thuộc bộ khung này trước khi viết chữ nào.

1. **Abstract**: bối cảnh, hướng đi hiện tại, mô hình của mình, các khối chính, số liệu, câu chốt.
2. **I. Introduction**: bài toán quan trọng, cách cũ, hạn chế, đề xuất, đóng góp đánh số, đoạn lộ trình bài.
3. **II. Related Work**: chia nhóm, mỗi công trình một điểm mạnh và một chữ “However”.
4. **III. Methodology, riêng CosPoint mở đầu bằng mục** ôn lại mô hình gốc: hình tổng quan, từng khối, công thức, hàm mất mát.
5. **IV. Experiments**: dữ liệu, cài đặt, ablation, so sánh, độ phức tạp, minh họa.
6. **V. Conclusion**: tóm lại, thừa nhận điểm yếu, hướng tiếp theo.

Bài ICT là thư ngắn 5 trang nên gộp Related Work vào phần mở đầu và gọi phần thí nghiệm là “Simulation results”. Bài Blockchain là tổng quan nên có khung riêng, thầy nói ở phần so sánh gần cuối.

### Mỗi phần dài bao nhiêu

Số từ đếm từ bản trích chữ, nên chỉ là con số gần đúng.

| Phần | HBSeNet | CosPoint | ICT | Blockchain |
| --- | --- | --- | --- | --- |
| Abstract | khoảng 200 từ | khoảng 250 từ | khoảng 100 từ | khoảng 240 từ |
| Mở đầu | 950 từ (11%) | 1.200 từ (9%) | khoảng 520 từ, gồm cả tổng quan | 2.200 từ, gồm cả so sánh với các tổng quan khác |
| Related Work | 1.930 từ (21%) | 830 từ (6%) | gộp vào mở đầu | không tách riêng |
| Phương pháp | 1.880 từ (21%) | 3.870 từ (28%) | khoảng 1,5 trang | thay bằng các mục theo chủ đề |
| Thí nghiệm | 3.980 từ (44%) | 7.660 từ (55%) | khoảng 2 trang | không có |
| Kết luận | 280 từ (3%) | 280 từ (2%) | khoảng 110 từ | 720 từ, gồm hướng nghiên cứu |
| Số hình / bảng | 5 / 6 | 6 / 5 | 6 / 3 | 6 / 3 |

### Ba điều em rút ra từ bảng này

- Phần thí nghiệm chiếm gần một nửa bài, có khi hơn. Reviewer Q1 đọc kỹ nhất chỗ này, nên thầy dồn chữ vào đây.
- Kết luận rất ngắn, chừng 280 từ. Ai đọc tới đó đã biết hết rồi, kết luận chỉ để chốt và hứa hẹn.
- Abstract bài dài khoảng 200 đến 250 từ, thư ngắn chỉ 100 từ. Thư ngắn bỏ câu bối cảnh, vào thẳng “We introduce”.

**Nhận định:** Phần thí nghiệm của CosPoint phình to một phần vì phải bổ sung theo góp ý phản biện. Bài tự ghi “as suggested during the review process, we also include the S3DIS dataset”. Nếu em muốn khỏi bị bắt thêm, hãy chuẩn bị sẵn ít nhất ba bộ dữ liệu và phần phân tích độ phức tạp ngay từ bản nộp đầu.

## Tiêu đề và cách đặt tên mô hình

Tiêu đề là thứ duy nhất ai cũng đọc. Thầy đặt tiêu đề theo ba mẫu, tuỳ loại bài.

### Ba mẫu tiêu đề

| Bài | Tiêu đề thật | Mẫu rút ra |
| --- | --- | --- |
| HBSeNet | HBSeNet: A Hybrid Bilateral Network for Accurate Semantic Segmentation of Remote Sensing Images | \[Tên mô hình\]: A \[đặc điểm kiến trúc\] Network for \[tính từ mục tiêu\] \[bài toán\] of \[loại dữ liệu\] |
| CosPoint | CosPoint Transformer: Enhancing 3-D Semantic Segmentation With Cosine Similarity Attention and Cross-Attention | \[Tên mô hình\]: Enhancing \[bài toán\] With \[cơ chế 1\] and \[cơ chế 2\] |
| ICT | A lightweight-to-diffusion framework for semantic image communications | A \[ý tưởng cốt lõi\] framework for \[bài toán\] |
| Blockchain | Blockchain for the metaverse: A Review | \[Công nghệ\] for \[lĩnh vực\]: A Review |

Em để ý mấy điều.

- Bài kỹ thuật dài đặt tên mô hình lên đầu, sau dấu hai chấm mới giải thích. Người ta nhớ cái tên, rồi mới nhớ nội dung.
- Sau dấu hai chấm luôn có đủ ba thứ: mô hình làm gì, làm bằng cách nào, trên dữ liệu gì.
- Có một tính từ chỉ mục tiêu: “Accurate” ở HBSeNet. CosPoint dùng động từ “Enhancing” vì đây là bản nâng cấp của một mô hình có sẵn.
- Thư ngắn ICT không có tên viết tắt trong tiêu đề. Tiêu đề nói thẳng ý tưởng “lightweight-to-diffusion”, tức nhẹ ở bên gửi, khuếch tán ở bên nhận.

### Đặt tên mô hình và các khối

Mỗi bài có một tên chính và một loạt tên viết tắt cho từng khối. Tên nào cũng ghép từ chữ cái đầu của những từ mô tả đúng ý tưởng.

| Bài | Tên chính | Tên các khối |
| --- | --- | --- |
| HBSeNet | HBSeNet = Hybrid Bilateral Segmentation Network | SAC (sequential atrous convolution), ISM (information synthesis module), bridge |
| CosPoint | CosPoint Transformer = Cosine/Cross Attention Superpoint Transformer, viết tắt CPT | CSA (cosine similarity attention), CA (cross-attention) |
| ICT | LDSeCom = Lightweight-to-Diffusion Semantic Communication | LSNet ở bên gửi, AFM-Net ở bên nhận, các khối EMB và FMB |

CosPoint giải thích tên ngay sau khi kể hai cải tiến. Đây là câu nên học thuộc:

> CosPoint: “With these two improvements, we name this upgraded version the Cosine/Cross Attention Superpoint Transformer (CosPoint Transformer).”

**Mẫu câu:** With these \[số\] improvements, we name this \[upgraded version / framework\] the \[tên đầy đủ\] (\[tên viết tắt\]).

Ba quy tắc thầy giữ trong cả bốn bài:

1. Tên đầy đủ kèm viết tắt chỉ xuất hiện một lần, ở lần đầu nhắc tới. Sau đó chỉ dùng viết tắt, không đổi qua lại.
2. Gắn “our” trước tên để người đọc phân biệt của mình với của người khác: “our LSNet”, “our AFM-Net”, “our model”.
3. Từ khoá của bài có chứa chính ý tưởng. ICT đưa “Lightweight-to-diffusion framework” vào danh sách từ khoá.

**Nhận định:** Tên tốt là tên đọc lên được và gợi đúng ý. “Cos” gợi cosine, “Point” gợi đám mây điểm, “HB” gợi hybrid bilateral. Em đặt tên xong thì thử nói to một lần, nếu vấp thì đổi.

**Nhận định:** Bài CosPoint ghi từ khoá “3-D sementic segmentation”, sai chính tả. Lỗi ở từ khoá thì máy tìm kiếm cũng không tìm ra, nên em soát kỹ phần này.

## Abstract: bảy câu, đúng thứ tự

Abstract của hai bài JSTARS giống nhau tới mức có thể đặt chồng lên nhau. Em cứ viết đúng bảy bước này, mỗi bước một hoặc hai câu.

| Bước | Viết gì | HBSeNet | CosPoint |
| --- | --- | --- | --- |
| 1 | Bài toán quan trọng, kể ba ứng dụng | có | có |
| 2 | Deep learning đã giúp bài toán tiến bộ | có | có |
| 3 | “In this article, we introduce” + tên + “a novel ...” | có | có |
| 4 | Ý tưởng cốt lõi hoặc mô hình gốc mình dựa vào | có | có |
| 5 | Từng khối mới và việc nó làm | có | có |
| 6 | Số liệu cụ thể trên bộ dữ liệu có tên | có | có |
| 7 | Câu chốt ý nghĩa hoặc nêu tên đối thủ bị vượt | có | có |

### Bước 1 và 2: mở bằng tầm quan trọng, rồi deep learning

> HBSeNet: “Semantic segmentation of aerial and satellite images plays a crucial role in a wide range of applications and services, catering to the increasing needs of environmental resource management, urban planning, and traffic safety.”

> CosPoint: “3-D semantic segmentation is a critical process in analyzing complex 3-D point cloud data, supporting applications across autonomous driving, urban planning, and environmental monitoring.”

Cùng một cách: bài toán, một tính từ mạnh (crucial, critical), rồi đúng ba ứng dụng.

**Mẫu câu:** \[Bài toán\] plays a crucial role in \[lĩnh vực\], catering to the increasing needs of \[ứng dụng 1\], \[ứng dụng 2\], and \[ứng dụng 3\].

> CosPoint: “This segmentation task has seen significant advances through deep learning, with convolutional neural networks and self-attention mechanisms enhancing accuracy compared to traditional methods.”

**Mẫu câu:** This \[task\] has seen significant advances through deep learning, with \[kỹ thuật 1\] and \[kỹ thuật 2\] enhancing \[chỉ số\] compared to traditional methods.

### Bước 3 và 4: giới thiệu mô hình và gốc gác của nó

> HBSeNet: “In this article, we introduce a hybrid bilateral segmentation network (HBSeNet), a novel semantic segmentation architecture. Inspired by the success of dual-path network models that replace conventional single-branch encoder–decoder architectures, we construct a model with the core idea of combining the context path and the spatial path...”

> CosPoint: “In this article, we introduce the CosPoint Transformer, a novel Transformer-based neural network for 3-D semantic segmentation using superpoints. Our model builds on the superpoint transformer by incorporating two major enhancements...”

Hai cách để nói mô hình từ đâu ra. HBSeNet nói “lấy cảm hứng từ một hướng”. CosPoint nói thẳng “xây trên một mô hình có sẵn” và đếm số cải tiến.

**Mẫu câu:**

- In this article, we introduce \[tên đầy đủ\] (\[viết tắt\]), a novel \[loại mô hình\] for \[bài toán\].
- Inspired by the success of \[hướng đi\], we construct a model with the core idea of \[ý tưởng\].
- Our model builds on \[mô hình gốc\] by incorporating two major enhancements: \[A\] and \[B\].

### Bước 5: mỗi khối một mệnh đề “làm gì”

> HBSeNet: “Moreover, HBSeNet innovates with auxiliary modules designed to enhance its performance, such as sequential atrous convolution, information synthesis module, and bridge for efficient multiscale feature extraction, fusion, and integration.”

Câu này khéo: ba khối đi với ba việc (extraction, fusion, integration) theo đúng thứ tự.

### Bước 6 và 7: số liệu và câu chốt

> HBSeNet: “In simulations, our model achieves a global accuracy of 92.04%, a mean intersection-over-union of 83.57%, and a mean boundary-F1-score of 90.23% when evaluated on the ISPRS Potsdam dataset, surpassing the state-of-the-art segmentation models, such as DeepLabV3+, SwinCNN, and ST-UNet.”

> CosPoint: “On DALES, it achieves a mean IoU of 80.2% and 97.6% overall accuracy. On the indoor S3DIS benchmark, it obtains 66.9% mIoU and 76.4% accuracy, showcasing high efficiency with only 206 K trainable parameters...”

> CosPoint: “These results highlight the CosPoint Transformer’s effectiveness and robustness as a highly efficient solution adaptable to various 3-D semantic segmentation tasks.”

**Mẫu câu:**

- In simulations, our model achieves \[chỉ số 1\] of \[x\]%, \[chỉ số 2\] of \[y\]%, and \[chỉ số 3\] of \[z\]% on \[bộ dữ liệu\], surpassing state-of-the-art models such as \[A\], \[B\], and \[C\].
- On \[bộ dữ liệu\], it obtains \[x\]% \[chỉ số\], showcasing high efficiency with only \[số\] trainable parameters.
- These results highlight \[tên\]’s effectiveness and robustness as \[vai trò của mô hình\].

### Thư ngắn thì rút gọn thế nào

Abstract của ICT chỉ năm câu, khoảng 100 từ, bỏ hẳn bước 1 và 2.

> ICT: “We introduce LDSeCom, a novel lightweight-to-diffusion framework for semantic image communication. LDSeCom addresses bandwidth constraints by developing LSNet, a lightweight, loop-based segmentation model at the sender, and an improved diffusion model guided by our AFM-Net at the receiver.”

> ICT: “On benchmark datasets, our LSNet achieves competitive accuracy with only 0.5M parameters, while our diffusion model improves image reconstruction quality by up to 28.51% mFID. The framework enables high-fidelity results from semantic maps compressed to 1∕80 of the original size, proving its efficiency for bandwidth-constrained scenarios.”

Vẫn đủ mô hình, khối, số liệu và câu chốt. Chỉ bỏ phần dẫn dắt.

### Quy tắc rút ra

- Abstract nào cũng có con số. Không có số thì reviewer không biết em hơn ai bao nhiêu.
- Nếu mô hình nhẹ, đưa số tham số vào (206 K, 759 K, 0.5M). Đó là điểm bán hàng chính.
- Khi mô hình không đứng đầu mọi nơi, dùng chữ vừa phải: “competitive accuracy”, “a compelling balance of high accuracy and efficiency”. Không nói quá số liệu.

**Nhận định:** Cả ba abstract bài kỹ thuật đều không nhắc điểm yếu. Điểm yếu để dành cho phần thí nghiệm và kết luận.

## Đặt vấn đề, động cơ và khoảng trống nghiên cứu

Phần mở đầu của thầy là một cái phễu. Rộng ở trên, hẹp dần, và đáy phễu chính là mô hình của em.

### Năm tầng của cái phễu

1. **Bài toán là gì, quan trọng ra sao.** Định nghĩa bài toán trong một câu, rồi kể ứng dụng.
2. **Hướng cũ và vì sao nó chưa đủ.** Kể vài công trình, rồi “However”.
3. **Hướng mới (thường là deep learning) đã làm được gì.** Một câu tổng kết cho thấy hướng này hơn hẳn.
4. **Nhưng hướng mới vẫn còn vấn đề.** Đếm rõ số vấn đề, nói từng cái cụ thể.
5. **“To address...” rồi đề xuất.** Mỗi vấn đề ở tầng 4 phải có một lời đáp ở tầng 5.

### Tầng 1: định nghĩa và tầm quan trọng

> HBSeNet: “Semantic segmentation, or pixel-level classification, stands as a fundamental and computationally demanding task in image-based remote sensing applications and services. The objective is to assign an appropriate semantic label for each pixel within a remote-sensing image.”

> ICT: “The rapid growth of multimedia traffic, especially image and video data, poses significant challenges in terms of bandwidth and energy consumption, pushing traditional communication paradigms to their limits \[1\].”

HBSeNet mở bằng định nghĩa. ICT mở bằng một sức ép thực tế (lưu lượng tăng, băng thông không đủ). Câu đầu tiên của ICT đã có trích dẫn.

**Mẫu câu:**

- &#91;Bài toán\], or \[cách gọi khác\], stands as a fundamental and \[tính từ\] task in \[lĩnh vực\]. The objective is to \[mục tiêu trong một câu\].
- The rapid growth of \[hiện tượng\] poses significant challenges in terms of \[ràng buộc 1\] and \[ràng buộc 2\], pushing \[cách làm cũ\] to their limits.

### Tầng 2 và 3: hướng cũ, rồi deep learning

> HBSeNet: “However, very high-resolution and large-scale RSIs exhibit complex spectral characteristics, potentially leading to emphasized intraclass variance and a decline in interclass variance, thereby challenging the efficiency of such methods.”

> HBSeNet: “Overall, DL-based methods have demonstrably outperformed traditional approaches by a significant margin.”

Câu “However” nói lý do kỹ thuật, không chỉ nói “còn hạn chế”. Đây là điểm khác giữa bài Q1 và bài yếu.

### Tầng 4: đếm và gọi tên từng vấn đề

> HBSeNet: “While several DL-based semantic segmentation methods have shown some applicable potential for RSIs, they face some substantial challenges. The large image sizes of RSIs often necessitate convolutional layers with expansive receptive fields... This, however, can lead to a significant increase in both model complexity and the number of learnable parameters.”

> HBSeNet: “In addition, unlike natural images where target objects frequently occupy a large region in the image, RSIs often contain diverse object categories dispersed across varying regions. This dispersion can result in inaccurate boundary segmentation...”

Vấn đề thứ nhất về độ phức tạp, vấn đề thứ hai về đối tượng phân tán. Cả hai đều gắn với đặc thù ảnh viễn thám, không phải vấn đề chung chung của deep learning.

Bài ICT làm khác: đi qua từng công trình, mỗi công trình có đúng một câu chỉ ra chỗ thiếu.

> ICT: “Despite reducing bandwidth via semantics, the system was still computationally heavy...”

> ICT: “However, the subjectivity of XAI, manual threshold tuning, and generator–discriminator imbalance remain key limitations...”

> ICT: “Although the method preserved overall structure and enhanced image diversity, it remained limited in maintaining fine-grained structural consistency...”

Rồi chốt lại bằng một câu gom hết các chỗ thiếu:

> ICT: “Overall, these diffusion-based methods lack efficient sender-side segmentation for resource-limited devices, and their receiver networks, often based on U-Net \[16\], remain limited in fine-detail reconstruction.”

Em nhìn kỹ: câu gom này có hai vế, bên gửi và bên nhận. Đóng góp của bài cũng chia đúng hai vế đó: LSNet cho bên gửi, AFM-Net cho bên nhận.

**Mẫu câu nêu chỗ thiếu của một công trình:**

- Despite \[điểm mạnh\], the \[method\] was still \[điểm yếu\].
- Although the method \[điểm mạnh\], it remained limited in \[điểm yếu\], which could affect \[hậu quả\].
- However, \[yếu tố 1\], \[yếu tố 2\], and \[yếu tố 3\] remain key limitations, making \[việc gì\] difficult.

**Mẫu câu gom khoảng trống:**

- While several \[hướng\] have shown some applicable potential for \[bài toán\], they face some substantial challenges.
- Overall, these \[hướng\] lack \[thiếu 1\], and \[thành phần\] remain limited in \[thiếu 2\].

### Khi làm bản nâng cấp của một mô hình có sẵn

CosPoint khen mô hình gốc SPT trước, rồi mới chỉ đúng một chỗ yếu.

> CosPoint: “Despite its impressive performance in 3-D semantic segmentation and its relatively lightweight design compared to many existing state-of-the-art (SOTA) methods, SPT relies heavily on data preprocessing, which may limit the network’s ability to fully exploit the potential of superpoints.”

**Mẫu câu:** Despite its impressive performance in \[bài toán\] and its \[điểm mạnh 2\], \[mô hình gốc\] relies heavily on \[điểm yếu\], which may limit \[hậu quả\].

**Nhận định:** Khen trước rồi chê sau giúp em không làm mất lòng nhóm tác giả gốc, những người rất có thể đang ngồi phản biện bài em. Chữ “may limit” cũng mềm hơn “limits”.

**Nhận định:** Điểm chung của cả ba bài: khoảng trống được viết sao cho đóng góp khớp vào đúng từng ô. Em viết danh sách đóng góp trước, rồi quay lại viết phần khoảng trống cho khớp, sẽ dễ hơn viết xuôi.

## Hướng giải quyết và danh sách đóng góp

Sau khoảng trống là ba việc liền nhau: một câu “To address”, một đoạn mô tả ngắn giải pháp, rồi danh sách đóng góp. Bài dài thêm một đoạn lộ trình ở cuối.

### Câu nối từ khoảng trống sang giải pháp

> HBSeNet: “To address the two abovementioned problems, we propose a semantic segmentation network model for RSIs, called the hybrid bilateral segmentation network (HBSeNet).”

> ICT: “To address the above-mentioned challenges, we propose a Lightweight-to-Diffusion Semantic Communication (LDSeCom) framework, a novel approach designed to balance transmission efficiency with high-fidelity image reconstruction.”

> CosPoint: “To address this limitation, we propose an upgraded version of SPT in this article, integrating advanced techniques to enhance the original architecture and better utilize superpoint features.”

Cả ba bài đều dùng “To address” và chỉ ngược về đúng chỗ thiếu vừa nêu (the two abovementioned problems, this limitation). Sau đó là một cụm nói mục tiêu cân bằng: “designed to balance \[A\] with \[B\]”.

**Mẫu câu:** To address the \[số\] abovementioned \[problems / challenges\], we propose \[tên đầy đủ\] (\[viết tắt\]), a novel approach designed to balance \[mục tiêu 1\] with \[mục tiêu 2\].

### Đoạn mô tả giải pháp trước danh sách

HBSeNet và CosPoint mô tả giải pháp bằng chữ trước khi liệt kê. HBSeNet dùng chuỗi “Specifically, we design...”, “In addition, inheriting theories from bilateral networks proposed in \[6\], \[7\], and \[8\]...”. CosPoint liệt kê hai cải tiến có tên in đậm, mỗi cải tiến có câu “This enhancement enables...”.

> CosPoint: “This improvement enhances segmentation performance and slightly reduces the network size. When combined with the replacement of MHA by CSA, the performance gains become even more significant.”

Câu này nói thêm một ý hay: hai cải tiến cộng hưởng với nhau. Phần ablation sau đó có mục riêng chứng minh điều này.

### Danh sách đóng góp

> HBSeNet: “In a nutshell, the key contributions of our work can be summarized as follows.”

> ICT: “Our main contributions are:”

HBSeNet có bốn đóng góp đánh số. ICT có bốn gạch đầu dòng. Cả hai theo đúng một thứ tự:

| Thứ tự | Loại đóng góp | HBSeNet | ICT |
| --- | --- | --- | --- |
| 1 | Cả mô hình / khung | “We propose a novel HBSeNet for RSI semantic segmentation, featuring a densely connected sequential architecture...” | “A novel LDSeCom framework that combines a lightweight semantic encoder... with a powerful, AFM-Net–guided diffusion decoder...” |
| 2 | Khối thứ nhất | “In the spatial path, we leverage atrous convolutions in an advanced structural connection...” | “Loop-based Segmentation Network (LSNet)... exploits a loop-based design to achieve an exceptional performance-to-parameter ratio...” |
| 3 | Khối thứ hai | “We enhance the conventional encoder–decoder architecture by integrating effective auxiliary modules...” | “For the receiver, Adaptive Feature Modulation Network (AFM-Net) improves the diffusion process...” |
| 4 | Thí nghiệm | “Through diversified simulations, HBSeNet achieves superior performance on diverse RSI datasets...” | “A comprehensive evaluation on Cityscapes and COCO-Stuff, proving LDSeCom’s robustness against channel noise...” |

Mỗi đóng góp khối đều có ba phần: tên khối, cách làm, và lợi ích. Ví dụ LSNet: “exploits a loop-based design” (cách làm) “to achieve an exceptional performance-to-parameter ratio, which is well-suited for deployment on resource-constrained devices” (lợi ích và nơi dùng).

**Mẫu đóng góp:**

1. We propose a novel \[tên\] for \[bài toán\], featuring \[đặc điểm kiến trúc chính\].
2. &#91;Tên khối 1\] exploits \[cách làm\] to achieve \[lợi ích\], which is well-suited for \[bối cảnh triển khai\].
3. For \[vị trí\], \[tên khối 2\] improves \[quá trình\] by \[cách làm\], which enables \[kết quả\].
4. A comprehensive evaluation on \[bộ dữ liệu 1\] and \[bộ dữ liệu 2\], proving \[tên\]’s \[tính chất\] compared to \[nhóm phương pháp\] \[trích dẫn\].

### Đoạn lộ trình bài

> HBSeNet: “The rest of this article is organized as follows. Section II undertakes a comprehensive review of related works. Section III describes the details of our proposed method. Section IV conducts the experimental validation of the proposed method, along with a comparative assessment against other methodologies. Finally, Section V concludes this article.”

CosPoint dùng gần như nguyên văn, chỉ đổi động từ (provides, details, presents) và thêm “against SPT and other methodologies”. Thư ngắn ICT bỏ hẳn đoạn này.

**Mẫu đoạn:** The rest of this article is organized as follows. Section II provides a comprehensive review of related work. Section III details our proposed \[tên\]. Section IV presents the experimental validation of the proposed method, along with comparative assessments against \[mô hình gốc\] and other methodologies. Finally, Section V concludes this article.

**Nhận định:** Đóng góp cuối cùng luôn là “đánh giá toàn diện”. Nó không phải ý tưởng mới nhưng giúp danh sách đủ bốn mục và hứa trước với reviewer rằng phần thí nghiệm sẽ chắc. Em chỉ viết câu này khi thí nghiệm thật sự chắc.

## Related Work: chia nhóm, khen một câu, chê một câu

Phần tổng quan công trình liên quan không phải chỗ kể lại lịch sử. Nó có một nhiệm vụ: dẫn người đọc tới đúng chỗ trống mà mô hình của em lấp vào.

### Bước 1: chia các công trình thành nhóm có tên

| Bài | Các nhóm |
| --- | --- |
| HBSeNet | A. Single-Branch Encoder–Decoder Models; B. Dual-Path Network Models |
| CosPoint | A. Point-Based; B. Voxel-Based; C. Graph-Based; D. Transformer-Based Methods |
| ICT | Không có mục riêng, kể theo dòng thời gian ngay trong mở đầu: GAN, rồi XAI, rồi diffusion |

Nhóm cuối cùng luôn là nhóm gần với mô hình của em nhất. HBSeNet kết thúc ở mạng hai nhánh, CosPoint kết thúc ở transformer. Người đọc đi từ xa tới gần.

HBSeNet còn vẽ hẳn một hình (Fig. 1) đặt ba kiến trúc cạnh nhau: dạng chữ U, dạng hai nhánh, và kiến trúc của bài. Một hình như vậy thay được nửa trang chữ.

### Bước 2: mở mỗi nhóm bằng một câu tổng

> HBSeNet: “The semantic segmentation models have typically studied single-branch encoder–decoder architectures. These models with a single and unified pathway unveil their capability by distilling intricate spatial details and global context into accurate pixel-level predictions.”

### Bước 3: mỗi công trình một điểm mạnh, một điểm yếu

> HBSeNet: “U-Net \[9\] introduced the U-shaped architectural design, which uses skip connections to link the encoder and decoder... However, its performance may suffer when dealing with complex scenes, due to its relatively shallow encoders.”

> HBSeNet: “With this beneficial feature, SegNet became a suitable solution for real-time applications, but it compromised the feature representation quality compared with other deeper architectures.”

> HBSeNet: “However, its initial versions might not have cutting-edge context aggregation methods, thus being easily overcome by other recent models motivated by FCN.”

Công trình nào cũng có ba nhịp: nó làm gì, nó được gì, nó thiếu gì. Chỗ thiếu luôn viết mềm: “may suffer”, “might not have”, “compromised”.

**Mẫu câu:**

- &#91;Tên\] \[trích dẫn\] introduced \[ý tưởng\], which \[cơ chế\]. This allows \[lợi ích\]. However, its performance may suffer when \[tình huống\], due to \[nguyên nhân\].
- With this beneficial feature, \[tên\] became a suitable solution for \[ứng dụng\], but it compromised \[điểm yếu\] compared with \[nhóm khác\].
- In \[trích dẫn\], \[tên\] prioritizes \[A\] over \[B\] by \[cách làm\].

### Bước 4: đóng nhóm cuối bằng chỗ trống dẫn tới mô hình của em

> CosPoint: “Transformer-based methods continue to gain popularity due to their scalability and effectiveness in capturing complex, long-range dependencies. However, these models often require extensive preprocessing and are computationally intensive, motivating the need for more efficient transformer-based architectures, such as the proposed CosPoint Transformer...”

Đây là câu nối cực kỳ gọn: điểm mạnh cả nhóm, “However” điểm yếu cả nhóm, rồi “motivating the need for” đúng thứ mô hình của bài đem lại.

**Mẫu câu:** \[Nhóm\] continue to gain popularity due to \[điểm mạnh\]. However, these models often \[điểm yếu\], motivating the need for more \[tính chất\] architectures, such as the proposed \[tên\], which \[làm gì\].

HBSeNet đóng cả phần bằng một đoạn tổng hợp:

> HBSeNet: “This intricate landscape of dual-path network models highlights the constant evolution in semantic segmentation. While each network possesses unique strengths and weaknesses, the unifying theme of exploiting the duality between spatial and semantic information remains a key driver of progress.”

### Khi mô hình của em xây trên một mô hình gốc

CosPoint giới thiệu SPT khá kỹ ngay trong Related Work, rồi ôn lại có công thức ở đầu phần Phương pháp (A. Brief Review of SPT). Mô hình gốc được khen rõ ràng:

> CosPoint: “Building on these ideas, SPT \[13\] represents a significant advancement by integrating the concept of superpoints with transformer architectures.”

**Nhận định:** HBSeNet dành 21% bài cho Related Work, CosPoint chỉ 6%. Bài nào đề xuất kiến trúc mới thì cần vẽ bản đồ rộng. Bài nâng cấp một mô hình có sẵn thì dồn chữ sang phương pháp và thí nghiệm.

**Nhận định:** Đoạn tổng hợp của HBSeNet kết bằng “Future research in this domain might focus on...”. Câu đó hơi lạc chỗ trong Related Work. Em nên kết bằng chỗ trống mà em lấp, như cách CosPoint làm.

## Phương pháp: hình, công thức, ký hiệu và lý do thiết kế

Phần phương pháp của thầy luôn trả lời ba câu cho từng khối: khối cũ thiếu gì, khối mới làm thế nào, vì sao làm vậy. Câu thứ ba là câu người mới viết hay bỏ quên nhất.

### Mở phần bằng cách đặt mình vào dòng chảy

> HBSeNet: “In the domain of semantic segmentation, recent advancements suggest that utilizing bilateral networks \[6\], \[7\], \[33\], \[34\] leads to superior segmentation performance compared to conventional single-branch...” ... “Building upon these concepts, our work introduces a novel network model that segregates the spatial and context paths...”

CosPoint làm cách khác: mục A ôn lại mô hình gốc SPT có công thức (1) đến (4), mục B mới là phần nâng cấp. Người đọc thấy rõ đâu là của người ta, đâu là của mình.

**Mẫu câu:** In the domain of \[lĩnh vực\], recent advancements suggest that utilizing \[hướng\] \[trích dẫn\] leads to superior \[chỉ số\] compared to \[hướng cũ\]. Building upon these concepts, our work introduces \[mô tả mô hình\].

### Mỗi khối: chê cái cũ, rồi đưa cái mới

> HBSeNet: “The ASPP employs parallel atrous convolutional layers with varying reception fields on the same input. Consequently, kernels with large receptive fields may not fully capitalize on the relevant information obtained through filters with smaller receptive fields, and vice versa.”

> HBSeNet: “To overcome these limitations, we propose a new approach via the architecture named SAC, transforming conventional parallel connections into a dense sequential connection.”

Ngắn gọn: khối cũ (ASPP) xếp song song nên các lớp không dùng được thông tin của nhau. Khối mới (SAC) xếp nối tiếp để lớp sau dùng được thông tin lớp trước.

**Mẫu câu:**

- &#91;Khối cũ\] employs \[cách làm\]. Consequently, \[hệ quả xấu\].
- To overcome these limitations, we propose \[tên khối\], transforming \[cách cũ\] into \[cách mới\].

### Khi ý tưởng chưa có chứng minh toán học: nói là giả thuyết

CosPoint là bài mẫu cho cách lập luận này. Thứ tự là: chỉ ra cơ chế cũ có thiên lệch, lấy ví dụ cụ thể, đưa cơ chế mới, nói rõ đây là giả thuyết, hẹn kiểm chứng bằng thí nghiệm, và thừa nhận chỗ còn trống về lý thuyết.

> CosPoint: “For example, superpoints representing large, dense structures (e.g., building facades, ground patches) might yield feature vectors with significantly larger norms compared to superpoints representing small, sparse objects (e.g., poles, traffic signs, fence segments)...”

> CosPoint: “This magnitude sensitivity can lead to a bias toward dominant structures and hinder the accurate segmentation of finer details or less prominent objects. To mitigate this potential bias, we introduce CSA.”

> CosPoint: “We hypothesize that this directional similarity provides a more robust and equitable measure for comparing the semantic content of superpoint features.”

> CosPoint: “Nevertheless, we recognize the value of formal theoretical guarantees, and a rigorous mathematical treatment of the optimization properties of CSA within graph-based transformer architectures remains an interesting and open avenue for future investigation.”

**Mẫu câu:**

- For example, \[trường hợp A\] might yield \[hiện tượng\] compared to \[trường hợp B\].
- This \[tính chất\] can lead to a bias toward \[X\] and hinder \[Y\]. To mitigate this potential bias, we introduce \[khối\].
- We hypothesize that \[cơ chế mới\] provides a more robust measure for \[việc gì\]. The empirical results from our ablation study support this hypothesis.
- Nevertheless, we recognize the value of formal theoretical guarantees, and a rigorous treatment of \[vấn đề\] remains an open avenue for future investigation.

**Nhận định:** Đoạn này có dấu hiệu được viết thêm khi trả lời phản biện (reviewer hỏi vì sao cosine tốt hơn). Em nên có sẵn đoạn “vì sao” này từ bản nộp đầu.

### Hình: một hình tổng quan, rồi mỗi khối quan trọng một hình

| Bài | Hình trong phần phương pháp |
| --- | --- |
| ICT | Fig. 1 tổng quan cả khung; Fig. 2 LSNet; Fig. 3 mô hình khuếch tán; Fig. 4 AFM-Net |
| HBSeNet | Fig. 2 các khối; Fig. 3 toàn bộ kiến trúc; thêm Algorithm 1 là mã giả của SAC |
| CosPoint | Fig. 3 kiến trúc CPT và các cơ chế mới |

Chú thích hình ngắn, tên hình kiểu “Overview of the LDSeCom framework.” Phần giải thích nằm trong thân bài, gọi hình bằng “as shown in Fig. 4”.

### Công thức và ký hiệu

Bốn quy tắc đều thấy rõ trong các bài kỹ thuật:

1. **Giải thích ký hiệu ngay sau công thức**, bắt đầu bằng “where” hoặc “Here,”. Ví dụ ICT: “Here, X\_hflip is obtained by applying a horizontal flip (hflip) operation to X, providing a complementary perspective of the image.”
2. **Ký hiệu nhiều thì gom vào bảng.** HBSeNet: “The detailed descriptions of the meaning of mathematical symbols used in (2) and (3) can be referred to Table I.”
3. **Sau công thức có một câu nói vì sao.** ICT: “MSE is suitable for denoising, as it matches the Gaussian noise assumption inherent in diffusion models.” và “Embedding t allows the model to recognize the noise level at each diffusion stage, which cannot be inferred from X\_in, enabling more accurate noise prediction.”
4. **Chọn thành phần quen thì nêu lý do và trích dẫn.** HBSeNet: “we utilize the ReLU activation function due to its remarkable success in constructing deep image segmentation networks \[6\], \[10\], \[17\].”

**Mẫu câu:**

- where \[ký hiệu 1\] and \[ký hiệu 2\] represent \[ý nghĩa\].
- &#91;Thành phần\] is suitable for \[việc gì\], as it \[lý do\].
- &#91;Thao tác\] allows the model to \[lợi ích\], which cannot be \[cách khác\], enabling \[kết quả\].
- We utilize \[thành phần\] due to its remarkable success in \[bối cảnh\] \[trích dẫn\].

### Con số nói lợi ích của thiết kế

Thầy không chỉ nói “nhẹ hơn”, mà nói nhẹ hơn bao nhiêu ngay trong phần phương pháp.

> ICT: “After N loops, the refined features X\_i^N are obtained, enabling deep feature extraction with only 1∕N of the parameters of N stacked layers.”

**Mẫu câu:** \[Thiết kế\] enables \[lợi ích\] with only \[tỷ lệ\] of the parameters of \[cách làm thông thường\].

### Hàm mất mát ở cuối

HBSeNet để hàm mất mát (công thức 5) ở cuối phần phương pháp, sau khi đã mô tả đủ kiến trúc. Người đọc hiểu mô hình trước, rồi mới tới cách huấn luyện.

## Thiết lập thí nghiệm: viết để người khác làm lại được

Mục tiêu của phần này chỉ có một: đọc xong, người khác tự chạy lại được. Em càng cụ thể, reviewer càng ít cớ để bắt bẻ.

### Đoạn lộ trình đầu phần thí nghiệm

> HBSeNet: “First, we provide a brief introduction to the datasets and a detailed description of our implementation. Then, we investigate the ablation studies, where we successively remove the improvement components from the model and compare the impact of each component on the model’s performance. The ablation study is implemented and evaluated on the UAVid dataset. Finally, we present a comparison in terms of both accuracy and processing speed between HBSeNet and other state-of-the-art models...”

Một đoạn này cho người đọc biết sẽ gặp gì, theo thứ tự nào, và ablation làm trên bộ nào.

**Mẫu đoạn:** First, we provide a brief introduction to the datasets and a detailed description of our implementation. Then, we investigate the ablation studies on \[bộ dữ liệu\], where we successively remove \[các khối\] and compare the impact of each component. Finally, we present a comparison in terms of both \[chỉ số độ chính xác\] and \[chỉ số tốc độ\] between \[tên\] and other state-of-the-art models.

### Dữ liệu: số cụ thể đến từng ảnh

- **Ba bộ dữ liệu** cho bài dài (HBSeNet: UAVid, Vaihingen, Potsdam; CosPoint: DALES, KITTI-360, S3DIS). Thư ngắn ICT dùng hai (Cityscapes, COCO-Stuff).
- **Nêu số lớp, số ảnh từng tập.** ICT: “Cityscapes provides 19 classes with 2975 training, 500 validation, and 1525 test images for urban scenes; COCO-Stuff adds diversity with 183 classes...”
- **Nêu cả mã từng ảnh nếu tự chia.** HBSeNet liệt kê đủ mã 17 ảnh huấn luyện và 7 ảnh kiểm định của Potsdam, kèm địa chỉ trang dữ liệu ở chân trang.
- **Nói vì sao chọn bộ này.** ICT: “This setup enables robust evaluation on both structured and complex scenes.”

### Thừa nhận điều kiện khác người ta, trước khi reviewer hỏi

> HBSeNet: “We only utilize the RGB bands of TOP mentioned above without ground reference data lacking eroded boundaries, and the evaluation results are, therefore, not as high as reported in some examples in the literature.”

> HBSeNet: “Due to the unavailability of segmentation masks in the testing set...” (nên bài đánh giá trên tập kiểm định)

**Mẫu câu:** We only utilize \[phạm vi dữ liệu\], and the evaluation results are, therefore, not as high as reported in some examples in the literature.

**Nhận định:** Đây là câu phòng thủ rất đáng học. Nó giải thích trước vì sao số của em thấp hơn số trong bài khác, thay vì để reviewer tự so và nghi ngờ.

### Cài đặt: đủ để chạy lại

Các bài nêu đủ những thứ sau. Em làm thành danh sách kiểm cho bài mình:

- Phần cứng (ICT ghi card RTX 2080), phiên bản phần mềm (CosPoint ghi rõ).
- Siêu tham số chính: ICT ghi “LSNet is configured with N = 5”, “configured with T = 1000 timesteps”. CosPoint gom cấu hình vào Table I.
- Hàm mất mát dùng khi huấn luyện: “The model is trained from scratch using the cross-entropy loss function.”
- Tăng cường dữ liệu, kích thước lô.
- Chỉ số đánh giá, viết đầy đủ lần đầu: “mean accuracy (mAcc) and mean intersection over union (mIoU)”.
- Chỉ số độ phức tạp: “the number of trainable parameters, inference time, and floating point operations (FLOPs)”.
- Điều kiện mô phỏng thực tế: ICT ghi “Gaussian noise is applied with SNRs from \[0:100\] dB to emulate practical channel conditions.”
- Số lần chạy lấy trung bình: HBSeNet ghi “All results are the average of each metric value over 3 executions.”

### So sánh công bằng

> CosPoint: “To ensure a fair comparison and isolate the effects of our proposed CSA and CA mechanisms, the core hyperparameters are largely adopted from the baseline SPT configuration presented in \[13\]. An exhaustive hyperparameter search is not conducted...”

> ICT: “The diffusion model is evaluated with both ground-truth and sender-predicted segmentation maps to enable a fair and realistic end-to-end performance analysis.”

Cả hai câu đều chặn trước một câu hỏi của reviewer. CosPoint chặn câu “có phải do em chỉnh tham số không”. ICT chặn câu “đánh giá trên nhãn chuẩn thì không thực tế”.

**Mẫu câu:**

- To ensure a fair comparison and isolate the effects of \[khối mới\], the core hyperparameters are largely adopted from \[mô hình gốc\] \[trích dẫn\].
- &#91;Mô hình\] is evaluated with both \[điều kiện lý tưởng\] and \[điều kiện thực tế\] to enable a fair and realistic end-to-end performance analysis.

## Ablation, so sánh và độ phức tạp: phần quyết định bài đậu hay rớt

Đây là phần dài nhất và quan trọng nhất. Thầy viết theo ba lớp: ablation để chứng minh từng khối có ích, so sánh để chứng minh cả mô hình tốt, độ phức tạp để chứng minh cái tốt đó không đắt.

### Công thức một đoạn bàn về kết quả

Hầu như đoạn nào cũng đi đủ bốn nhịp:

1. **Kết quả có số:** bỏ khối X thì chỉ số đổi bao nhiêu phần trăm, trên bộ nào.
2. **Lý do:** “due to...”, “since...”.
3. **Cái giá phải trả:** “However, ... comes at the cost of...”.
4. **Kết luận nhỏ:** “Therefore...”, “confirming...”.

> ICT: “Without EMB, image quality drops notably, mFID increases by 64.47% on Cityscapes and 11.21% on COCO-Stuff, due to the loss of timestep-aware denoising... The combined removal yields the worst outcome, with mFID increasing by 85.39% on Cityscapes, confirming the critical role of both EMB and FMB in AFM-Net.”

**Mẫu câu:** Without \[khối\], \[chỉ số\] drops notably by \[x\]% on \[bộ 1\] and \[y\]% on \[bộ 2\], due to the loss of \[chức năng của khối\]. The combined removal yields the worst outcome, confirming the critical role of both \[A\] and \[B\].

### Ablation: bỏ từng khối, đặt tên biến thể gọn

- HBSeNet đặt tên biến thể kiểu CP, CP(B), CP(ISM), CP(ISM+B), rồi thêm nhánh không gian. Nhìn tên là biết biến thể có gì.
- ICT đánh số biến thể B1 đến B3 và đổi từng yếu tố một (số vòng lặp N, có hay không lật ảnh).
- CosPoint có thêm một mục riêng cho siêu tham số (Table III: số đầu chú ý 8/16/32, Dk 2/4/8).

Thầy không thổi phồng khối nào đóng góp ít:

> HBSeNet: “...however, the detailed improvements presented in Table II are not impressive.”

> HBSeNet: “However, it is worth noting that the computation complexity of the model increases with the significant increase in a number of learnable parameters \[approximately 2.4 millions (M)\] and the processing speed being slower than the non-ISM model...”

Rồi chốt phần ablation bằng một đoạn tóm tắt:

> HBSeNet: “In summary, the ablation study provides a comprehensive overview of the importance and effects of each module on the model’s performance. Indeed, all modules proposed in HBSeNet contribute to improved accuracy, with ISM and the spatial path having the most significant impact. However, this enhanced accuracy comes with increased model complexity...”

Khi chọn một giá trị siêu tham số, giải thích bằng đánh đổi:

> CosPoint: “Therefore, the choice of Dk = 4 represents a well-reasoned tradeoff. It achieves significantly better performance than Dk = 2 while being considerably more efficient in terms of both model size and inference speed compared to Dk = 8.”

**Mẫu câu:**

- In summary, the ablation study provides a comprehensive overview of the importance and effects of each module. Indeed, all modules contribute to improved accuracy, with \[A\] and \[B\] having the most significant impact. However, this enhanced accuracy comes with \[cái giá\].
- Therefore, the choice of \[giá trị\] represents a well-reasoned tradeoff. It achieves significantly better performance than \[giá trị nhỏ\] while being considerably more efficient than \[giá trị lớn\].

### So sánh với mô hình khác: thừa nhận khi thua, rồi đổi khung

Điểm đáng học nhất của thầy là không giấu chỗ thua. Thừa nhận bằng số, rồi chuyển sang thước đo mà mình mạnh.

> ICT: “DeepLabV3+ \[6\] and SegFormer \[7\] achieve higher segmentation accuracy, with mAcc exceeding that of LSNet by 4.24% and 7.00% on Cityscapes, respectively. However, this improvement comes at the cost of significantly higher computational complexity...”

> CosPoint: “...it trails slightly behind KPConv with 81.1% mIoU, which utilizes computationally intensive kernel point convolutions. However, the narrow performance gap (around 0.9% mIoU) underscores CPT’s capability to achieve near SOTA accuracy on this challenging benchmark...”

> HBSeNet: “On the other hand, our proposed model yields only 5.69% mean IoU for humans class. Although it is the best performance compared with other state-of-the-art methods, our model still does not have significant improvements in segmenting small objects, which forms a critical weakness of HBSeNet...”

**Mẫu câu:**

- &#91;Đối thủ A\] and \[đối thủ B\] achieve higher \[chỉ số\], exceeding that of \[tên\] by \[x\]% and \[y\]%. However, this improvement comes at the cost of significantly higher computational complexity: \[số liệu\].
- &#91;Tên\] trails slightly behind \[đối thủ\] with \[x\]%, which utilizes \[cách làm nặng\]. However, the narrow performance gap (around \[z\]%) underscores \[tên\]’s capability to achieve near SOTA accuracy.
- Our model yields only \[x\]% for \[lớp khó\]. Although it is the best performance compared with other methods, \[tên\] still does not have significant improvements in \[trường hợp\], which forms a critical weakness.

### Độ phức tạp: nói bằng tỷ lệ “gấp bao nhiêu lần”

Con số tuyệt đối khó nhớ, tỷ lệ thì đập vào mắt. Thầy dùng tỷ lệ ở cả ba bài kỹ thuật.

> ICT: “UNet \[5\], with 14.3M parameters (28× more than LSNet), yields the lowest performance...”

> CosPoint: “KPConv, despite its slightly higher accuracy, requires 14 M parameters (around 68 times more than CPT) and takes 110.6 s for inference (approximately 108 times longer than CPT).”

> CosPoint: “CPT achieves 98.9% of KPConv’s mIoU on DALES with less than 1.5% of its parameters and is approximately 108 times faster.”

> HBSeNet: “...HBSeNet with 36.5 M parameters can maintain a superior efficiency with around 3 times smaller of model size while achieving exceptional accuracy.”

**Mẫu câu:**

- &#91;Đối thủ\], despite its slightly higher accuracy, requires \[số\] parameters (around \[k\] times more than \[tên\]).
- &#91;Tên\] achieves \[x\]% of \[đối thủ\]’s \[chỉ số\] with less than \[y\]% of its parameters and is approximately \[k\] times faster.

Câu thứ hai là câu mạnh nhất khi em thua về độ chính xác. Nó đổi câu hỏi từ “ai cao hơn” sang “ai đáng tiền hơn”.

### Trung thực về giới hạn của chính mình

> ICT: “Although this configuration reduces the inference time by approximately 1.8× and the FLOPs by 2×, it still fails to achieve real-time performance, requiring 6.75 s to generate a single image... Therefore, the accuracy-oriented 1000-timestep configuration is more favorable for maintaining reconstruction fidelity.”

> ICT: “Although this represents a degradation from the upper bound (mFID: 209.52) due to segmentation errors in challenging classes, the result confirms the practical viability and effectiveness of the proposed framework...”

Câu thứ hai là mẫu cho việc báo kết quả thực tế thấp hơn kết quả lý tưởng: nêu cả hai số, nêu nguyên nhân, rồi nói kết quả vẫn chứng minh được điều gì.

### Đoạn phân tích so sánh cuối cùng

HBSeNet có một đoạn riêng mở bằng chữ in đậm “Insightful comparative analysis”. Đoạn này đi qua từng đối thủ, mỗi đối thủ một điểm mạnh và một “However”, rồi chốt:

> HBSeNet: “In contrast, the densely connected sequential architecture of HBSeNet ensures efficient information flow between layers, enhancing feature reuse and improving segmentation accuracy.”

**Mẫu câu:** In contrast, the \[đặc điểm kiến trúc\] of \[tên\] ensures \[lợi ích 1\], enhancing \[lợi ích 2\] and improving \[chỉ số\].

### Bảng và hình minh họa kết quả

- Bảng so sánh in đậm số tốt nhất và ghi rõ ở chân bảng. HBSeNet ghi: “The values are bolded to emphasize their superiority.”
- Có cột tham số, thời gian, FLOPs ngay trong bảng so sánh, không tách riêng.
- Có bảng theo từng lớp cho mỗi bộ dữ liệu (HBSeNet: Table IV đến VI; CosPoint: Table IV).
- Hình minh họa khoanh vùng chỗ khác biệt: HBSeNet dùng khung màu hồng, CosPoint dùng ô vuông xanh và bản đồ lỗi.
- ICT vẽ kết quả theo nhiều mức nhiễu (SNR) và viết số cụ thể cho từng mức trong thân bài.

**Nhận định:** CosPoint có báo số liệu ghi là “estimated” cho biến thể dùng additive attention. Em đừng bắt chước chỗ này. Số nào vào bảng thì phải là số em đã chạy thật.

## Thảo luận, kết luận và hướng tiếp theo

### Thảo luận nằm ngay trong phần thí nghiệm

Không bài kỹ thuật nào của thầy có mục Discussion tách riêng. CosPoint đặt tên mục IV là “Experimental Results and Discussion”. ICT đặt mục 3.2 là “Results and discussions”. Nghĩa là bảng nào cũng đi kèm đoạn giải thích vì sao, ngay bên cạnh.

Khi một câu hỏi nằm ngoài phạm vi bài, thầy nói rõ và vẫn đưa ra điều mình có:

> CosPoint: “A formal stratification by such specific scene types would necessitate either explicit, publicly available room-type labels... which is beyond the scope of this work. However, our current class-wise analysis on S3DIS, detailed in Table IV, implicitly provides insights into CPT’s performance across varied indoor contexts.”

**Mẫu câu:** \[Phân tích X\] would necessitate \[điều kiện em không có\], which is beyond the scope of this work. However, our \[phân tích hiện có\], detailed in \[bảng\], implicitly provides insights into \[vấn đề\].

### Kết luận: ba đoạn, khoảng 280 từ

HBSeNet và CosPoint có kết luận cùng một khung:

| Đoạn | Viết gì | Câu mở trong bài |
| --- | --- | --- |
| 1. Tóm lại | Mô hình là gì, các khối, đã đánh giá trên đâu, số liệu chính | “In this work, we presented a novel...” / “In this work, we propose CPT...” |
| 2. Hạn chế | Điểm yếu cụ thể và nguyên nhân có thể | “However, it is important to acknowledge some drawbacks of HBSeNet.” / “Despite these promising results, challenges remain.” |
| 3. Hướng tiếp theo | Mỗi hạn chế một hướng, có tên kỹ thuật cụ thể | “Future research directions could explore...” / “Future work could address these challenges by exploring several avenues.” |

#### Đoạn 1: tóm lại, không chép lại abstract

> HBSeNet: “In this work, we presented a novel semantic segmentation model with outstanding performance in the field of remote sensing. To achieve this, we proposed several enhancements to the model: ...”

> HBSeNet: “The results reveal that our model achieved a moderate segmentation speed, but appreciably excels in accuracy when compared to other state-of-the-art models.”

Câu thứ hai đáng học: nói thẳng tốc độ chỉ ở mức vừa, rồi mới khoe độ chính xác. Người đọc tin cái khoe hơn vì em đã thành thật cái yếu.

#### Đoạn 2: hạn chế có nguyên nhân

> HBSeNet: “The accuracy of HBSeNet for small objects remains lower than desired, potentially due to limitations in capturing sufficient meaningful information of small objects...”

> CosPoint: “While CPT significantly reduces segmentation errors in small, densely packed, and geometrically complex regions, both CPT and SPT still struggle with extremely small, rarely appearing, or fine-grained objects. These limitations stem from the intrinsic difficulty of recognizing underrepresented objects...”

Hạn chế ở kết luận khớp với điểm yếu đã thừa nhận ở phần so sánh (lớp người 5.69% của HBSeNet). Không có hạn chế nào xuất hiện lần đầu ở kết luận.

#### Đoạn 3: hướng tiếp theo có tên kỹ thuật

> HBSeNet: “Future research directions could explore techniques for small object segmentation (such as multiscale attention mechanism and data augmentation) and investigate methods (such as network pruning, knowledge distillation, and depthwise separable convolution) to optimize the network architecture for faster processing while maintaining accuracy.”

Mỗi hạn chế ở đoạn 2 có đúng một hướng ở đoạn 3: vật nhỏ thì có multiscale attention, chậm thì có pruning và distillation.

**Mẫu đoạn kết luận:**

- In this work, we presented \[tên\], a novel \[loại\] for \[bài toán\]. To achieve this, we proposed \[khối 1\] to \[việc 1\] and \[khối 2\] to \[việc 2\]. Extensive evaluations on \[bộ 1\], \[bộ 2\], and \[bộ 3\] reveal that our model achieves \[mức tốc độ\], but appreciably excels in \[điểm mạnh\] compared to state-of-the-art models.
- However, it is important to acknowledge some drawbacks of \[tên\]. \[Điểm yếu 1\] remains lower than desired, potentially due to \[nguyên nhân\]. In addition, \[điểm yếu 2\].
- Future research directions could explore \[hướng cho yếu 1\] (such as \[kỹ thuật a\] and \[kỹ thuật b\]) and investigate \[hướng cho yếu 2\] (such as \[kỹ thuật c\]).

### Thư ngắn: một đoạn khoảng 110 từ

> ICT: “This paper has presented LDSeCom, a semantic image communication framework that integrated a lightweight LSNet model at the sender and an improved diffusion model guided by AFM-Net at the receiver. LSNet allowed efficient semantic compression through iterative convolution while preserving segmentation accuracy, making it well-suited for resource-constrained devices.”

> ICT: “Future work will consider realistic wireless channels with Doppler and fading, broader datasets, and improved diffusion robustness at low SNRs.”

Câu hướng tiếp theo của ICT gói ba hướng vào một câu. Nhận định của Claude: ba hướng đó khớp với giới hạn của chính thí nghiệm trong bài: kênh truyền mới chỉ mô phỏng nhiễu Gauss, dữ liệu mới có hai bộ, độ bền ở SNR thấp chưa được xử lý riêng.

**Nhận định:** Câu hướng tiếp theo cũng là cách thầy giữ chỗ cho bài sau. Em viết hướng nào thì nên là hướng nhóm mình thật sự có thể làm tiếp.

## Văn phong: cách dựng đoạn, từ nối và mức độ khẳng định

### Cách dựng một đoạn

Hầu hết các đoạn trong bốn bài đi theo một nhịp:

1. **Câu chủ đề** nói đoạn này về gì.
2. **Chi tiết** mở bằng “Specifically,” hoặc “For example,”.
3. **Đảo chiều** bằng “However,” (hạn chế, cái giá, điểm thua).
4. **Hệ quả** bằng “Thus,”, “Therefore,”, “Consequently,” hoặc mệnh đề “thereby...”.

Chữ “However” xuất hiện 55 lần trong bốn bài. Đó là cái bản lề của cả lối viết: khen rồi chỉ chỗ thiếu, đưa số rồi nói cái giá.

### Từ nối hay dùng (đếm trên cả bốn bài)

| Từ | Số lần | Dùng để |
| --- | --- | --- |
| However | 55 | Đảo chiều, nêu hạn chế |
| Thus | 27 | Suy ra hệ quả |
| Specifically | 26 | Đi vào chi tiết sau một câu tổng |
| Notably | 22 | Kéo mắt người đọc vào một con số hoặc chi tiết |
| In addition / Furthermore | 17 / 17 | Thêm ý cùng chiều |
| We propose / We introduce | 14 / 6 | Giới thiệu cái của mình |
| Moreover / Consequently / Thereby | 11 mỗi từ | Thêm ý, nêu hệ quả |
| Accordingly | 9 | Nối giữa thiết kế và lý do |
| In summary | 5 | Chốt một mục dài |

### Ngôi kể và thì

- Dùng “we” và “our” chủ động: “we propose”, “our model achieves”. Không trốn vào câu bị động.
- Mô tả mô hình và kết quả bằng thì hiện tại: “CPT achieves”, “LSNet efficiently compresses”.
- Kể công trình của người khác bằng thì quá khứ: “U-Net \[9\] introduced”, “the study \[4\] proposed”.
- Kết luận thư ngắn dùng hiện tại hoàn thành: “This paper has presented LDSeCom”.

### Mức độ khẳng định: mạnh với số, mềm với lý do

Thầy dùng từ mạnh khi có số đỡ lưng, và dùng từ mềm khi đoán nguyên nhân.

- **Từ mạnh, đi kèm số:** novel (23 lần), superior (25), state-of-the-art/SOTA (30), remarkable, exceptional, compelling.
- **Từ mềm, đi kèm lý do:** potentially (16 lần), may, might, likely due to.

> HBSeNet: “...potentially due to limitations in capturing sufficient meaningful information of small objects...”

> CosPoint: “...likely due to an effective mechanism for aggregating spatial and feature information inherent in its design.”

**Nhận định:** Đây là lý do người đọc tin văn của thầy. Kết quả đo được thì nói chắc, còn lý giải chưa kiểm chứng thì nói là “có lẽ”. Em đảo ngược hai cái này là reviewer bắt ngay.

### Viết số liệu trong câu

- Số đi liền tên chỉ số và tên bộ dữ liệu: “mean IoU of 80.2% and 97.6% overall accuracy” trên DALES.
- So với đối thủ bằng hiệu số hoặc tỷ lệ: “exceeding that of LSNet by 4.24% and 7.00%”, “28× more than LSNet”.
- Giải thích đầy đủ chữ viết tắt của chỉ số ở lần đầu, kể cả ở abstract: “a mean intersection-over-union of 83.57%”.

### Lỗi trong bài mà em đừng chép theo

Bài Q1 vẫn lọt lỗi. Mấy lỗi dưới đây có thật trong bốn bài:

- CosPoint: từ khoá “sementic”, tiêu đề mục con “Computational Profile Analaysis”.
- HBSeNet: có một chỗ viết “archives” thay vì “achieves”; một chỗ ghi “As mentioned in Section II” trong khi nội dung đó nằm ở Section III.
- Blockchain: “Play-to-Ern” thay vì “Play-to-Earn”.
- Cấu trúc câu lủng củng: HBSeNet “with around 3 times smaller of model size”; CosPoint có một câu ghép hai động từ “support this hypothesis, demonstrating... are designed to validate”.

**Nhận định:** Một lần soát chính tả và đối chiếu số mục tham chiếu trước khi nộp sẽ bắt được hết mấy lỗi này. Bài vẫn đăng được, nhưng người đọc kỹ sẽ thấy.

## Bài kỹ thuật và bài tổng quan khác nhau ở đâu

Bài Blockchain là bài tổng quan, 8 tác giả, 116 tài liệu tham khảo. Nó không có mô hình, không có thí nghiệm. Thứ nó bán là một cách sắp xếp lĩnh vực mà chưa ai làm.

### So sánh từng phần

| Phần | Bài kỹ thuật (HBSeNet, CosPoint, ICT) | Bài tổng quan (Blockchain) |
| --- | --- | --- |
| Câu mở abstract | Tầm quan trọng của bài toán | Một sự kiện thời sự: “Since Facebook officially changed its name to Meta in Oct. 2021...” |
| Câu giới thiệu | “we introduce \[mô hình\]” | “we aim to provide an extensive survey on...” |
| Thân abstract | Khối và số liệu | Chuỗi “We first present... Next, we extensively discuss... Finally...” |
| Khoảng trống | Mô hình cũ còn yếu ở đâu | Chưa có bài tổng quan nào phủ đúng góc này |
| Bằng chứng khoảng trống | Bảng so sánh kết quả | Table 1 đánh dấu tích so với các bài tổng quan khác, cột cuối là “Ours” |
| Đóng góp | Khối mới + đánh giá | “Firstly... Secondly... Thirdly... Fourthly... Finally”, mỗi ý là một mục lớn của bài |
| Phương pháp | Kiến trúc, công thức | Mục 1.2 Systematic literature survey: nguồn tìm, từ khoá, cách lọc |
| Thân bài | Mỗi khối một mục | Mỗi khía cạnh một mục, lặp cùng một khung bốn tiểu mục |
| Bảng | Kết quả đo | Ma trận tác động (mức thấp, vừa, cao) và bảng so sánh dự án thật |
| Kết luận | 280 từ, có hạn chế của mô hình | 720 từ, phần lớn là hướng nghiên cứu cho cả lĩnh vực |

### Cái khung bốn tiểu mục lặp lại

Đây là bí quyết của bài tổng quan này. Mỗi khía cạnh kỹ thuật (thu thập, lưu trữ, chia sẻ, tương thích, riêng tư dữ liệu) và mỗi công nghệ nền (IoT, digital twin, AI, big data, XR) đều có đúng bốn tiểu mục:

1. **Introduction:** khía cạnh này là gì trong metaverse.
2. **Challenges:** nó gặp vấn đề gì.
3. **How blockchain can help:** blockchain giải quyết thế nào, dẫn công trình cụ thể.
4. **Summary:** tóm lại, kể cả chỗ blockchain chưa làm được.

Người đọc chỉ cần học khung một lần là đọc được cả mười mục. Người viết thì không bao giờ bỏ sót phần thách thức.

Phần Summary không chỉ khen blockchain:

> Blockchain: “Although blockchain technology will enable data acquisition systems to overcome these constraints, blockchain can be slow due to its complexity and distributed nature \[54\]... To address these issues in data acquisition systems, there is still room for research in developing matured blockchain for the metaverse.”

**Mẫu câu:** Although \[công nghệ\] will enable \[hệ thống\] to overcome these constraints, \[công nghệ\] can be \[hạn chế\] due to \[nguyên nhân\]. To address these issues, there is still room for research in \[hướng\].

### Những cách riêng của bài tổng quan

- **Tiêu đề mục dạng câu hỏi** ở phần kiến thức nền: “What is the metaverse?”, “What are enabling technologies of metaverse?”, “What are applications of the metaverse?”.
- **Câu khẳng định tính mới:** “To the best of our knowledge, there has not been a study that discusses the utilization of blockchain for the metaverse applications.”
- **Nhìn về thực tế:** mục 5 so sánh bốn dự án có thật (Decentraland, Sandbox, Axie Infinity, Illuvium) theo chuỗi khối, chuẩn token, đồng tiền, ứng dụng.
- **Kết luận mở bằng câu tổng:** “The paper has comprehensively investigated and analyzed the roles and impacts of blockchain for the foundation and development of applications and services in the metaverse.” Sau đó là các hướng nghiên cứu có tên.

### Điểm chung của cả hai loại

- Cả hai đều chứng minh khoảng trống bằng một bảng, không chỉ bằng lời.
- Cả hai đều có một hình tổng quan sớm để người đọc nắm cấu trúc.
- Cả hai đều có đoạn lộ trình bài ở cuối mở đầu (bài tổng quan đặt thành mục 1.3 Paper organization).
- Cả hai đều nói rõ cái yếu: bài kỹ thuật nói cái yếu của mô hình, bài tổng quan nói cái yếu của công nghệ.

**Nhận định:** Bài tổng quan này có 8 tác giả từ nhiều nước. Bài tổng quan Q1 thường cần mạng lưới cộng tác rộng để phủ đủ mảng. Nếu em mới bắt đầu, làm bài kỹ thuật trước thì dễ tự chủ hơn.

**Nhận định:** Mục phương pháp tìm tài liệu (1.2) của bài này khá ngắn so với chuẩn tổng quan hệ thống hiện nay. Nếu em viết tổng quan, nên ghi rõ số bài tìm được, số bài giữ lại ở mỗi bước lọc.

## Bảng kiểm trước khi nộp bài

Em đặt bài của mình cạnh danh sách này. Dòng nào chưa đánh dấu được thì sửa xong rồi mới nộp.

### Tiêu đề và tên

- [ ] Tiêu đề có tên mô hình, cách làm chính, bài toán và loại dữ liệu.
- [ ] Tên mô hình là viết tắt có nghĩa, đọc lên được, giải thích đầy đủ một lần ở lần đầu nhắc tới.
- [ ] Mỗi khối mới có tên viết tắt riêng và dùng thống nhất từ đầu đến cuối.
- [ ] Từ khoá không sai chính tả và có chứa ý tưởng chính.

### Abstract

- [ ] Đủ bảy bước: tầm quan trọng, hướng hiện tại, “we introduce”, gốc ý tưởng, các khối, số liệu, câu chốt.
- [ ] Có ít nhất một con số kết quả gắn với tên bộ dữ liệu.
- [ ] Có số tham số nếu mô hình nhẹ là điểm mạnh.
- [ ] Có tên các đối thủ bị vượt, hoặc câu cân bằng độ chính xác và hiệu quả nếu không đứng đầu mọi nơi.
- [ ] Khoảng 200 đến 250 từ cho bài dài, khoảng 100 từ cho thư ngắn.

### Mở đầu

- [ ] Đủ năm tầng phễu: bài toán, hướng cũ, hướng mới, vấn đề còn lại, “To address”.
- [ ] Mỗi “However” nói lý do kỹ thuật, không chỉ nói “còn hạn chế”.
- [ ] Số vấn đề nêu ra được đếm rõ (“the two abovementioned problems”).
- [ ] Có một câu gom khoảng trống (“Overall, these methods lack...”).
- [ ] Mỗi vế của khoảng trống khớp với một đóng góp.
- [ ] Bốn đóng góp: cả mô hình, khối 1, khối 2, đánh giá. Mỗi đóng góp khối có cách làm và lợi ích.
- [ ] Có đoạn lộ trình “The rest of this article is organized as follows” (bài dài).

### Related Work

- [ ] Chia thành nhóm có tên, nhóm gần mình nhất để cuối.
- [ ] Mỗi công trình có việc nó làm, điểm mạnh, và một điểm yếu viết mềm.
- [ ] Nhóm cuối kết bằng câu “motivating the need for... such as the proposed \[tên\]”.
- [ ] Có một hình so sánh kiến trúc nếu đề xuất kiến trúc mới.

### Phương pháp

- [ ] Mở bằng câu đặt mô hình vào dòng nghiên cứu, hoặc mục ôn lại mô hình gốc.
- [ ] Có một hình tổng quan và mỗi khối quan trọng một hình.
- [ ] Mỗi khối: khối cũ thiếu gì, khối mới làm gì, vì sao làm vậy.
- [ ] Ký hiệu nào cũng được giải thích ngay sau công thức, hoặc gom trong một bảng ký hiệu.
- [ ] Sau công thức quan trọng có một câu nói vì sao (“X is suitable for..., as...”).
- [ ] Ý tưởng chưa có chứng minh toán học được nói là giả thuyết, có ví dụ cụ thể, và hẹn kiểm chứng bằng ablation.

### Thiết lập thí nghiệm

- [ ] Có đoạn lộ trình đầu phần thí nghiệm (First, Then, Finally).
- [ ] Ba bộ dữ liệu cho bài dài, có số lớp và số mẫu từng tập, có mã mẫu nếu tự chia.
- [ ] Ghi phần cứng, phần mềm, siêu tham số, hàm mất mát, tăng cường dữ liệu, số lần chạy lấy trung bình.
- [ ] Viết đầy đủ tên chỉ số ở lần đầu, có cả chỉ số độ phức tạp (tham số, thời gian, FLOPs).
- [ ] Có câu về so sánh công bằng (giữ siêu tham số của mô hình gốc, hoặc đánh giá cả điều kiện lý tưởng và thực tế).
- [ ] Đã giải thích trước nếu điều kiện dữ liệu khiến số thấp hơn số trong bài khác.

### Ablation, so sánh, độ phức tạp

- [ ] Ablation bỏ từng khối một, tên biến thể nhìn là hiểu.
- [ ] Mỗi đoạn kết quả có đủ: số, lý do, cái giá, kết luận nhỏ.
- [ ] Có đoạn “In summary, the ablation study...” chốt phần ablation.
- [ ] Giá trị siêu tham số được chọn có giải thích bằng đánh đổi.
- [ ] Chỗ thua đối thủ được nêu bằng số, rồi đổi sang thước đo hiệu quả.
- [ ] Độ phức tạp nói bằng tỷ lệ “gấp k lần” hoặc “đạt x% với y% tham số”.
- [ ] Có bảng theo từng lớp và hình minh họa có khoanh vùng chỗ khác biệt.
- [ ] Số tốt nhất in đậm và chân bảng nói rõ điều đó.
- [ ] Không có số nào là ước lượng. Số nào vào bảng cũng đã chạy thật.

### Kết luận

- [ ] Ba đoạn: tóm lại, hạn chế, hướng tiếp theo. Khoảng 280 từ cho bài dài.
- [ ] Hạn chế ở kết luận đã xuất hiện trong phần so sánh, kèm nguyên nhân có thể.
- [ ] Mỗi hạn chế có một hướng tiếp theo, có tên kỹ thuật cụ thể.

### Văn phong và soát lỗi

- [ ] Dùng “we”, “our” chủ động. Hiện tại cho mô hình của mình, quá khứ cho công trình của người khác.
- [ ] Từ mạnh chỉ đi với số liệu. Lý giải chưa kiểm chứng dùng “potentially”, “likely”, “may”.
- [ ] Đã soát chính tả tiêu đề mục, từ khoá, tên riêng.
- [ ] Đã đối chiếu mọi câu “as mentioned in Section X” với đúng mục.
- [ ] Đã chuẩn bị sẵn phần reviewer hay đòi thêm: bộ dữ liệu thứ ba, phân tích độ phức tạp, đoạn giải thích vì sao cơ chế mới tốt hơn.
