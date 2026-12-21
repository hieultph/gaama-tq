# Agentic AI trên ESWA và EAAI 2025-2026: tổng hợp và hướng đề tài

Dec 17, 2026 · @Andrew

## Cách làm và giới hạn

- Nguồn danh sách: OpenAlex, lọc theo ISSN của Expert Systems with Applications (ESWA, 0957-4174) và Engineering Applications of Artificial Intelligence (EAAI, 0952-1976), xuất bản từ 01/2025.
- Số bài tìm được: ESWA có 59 bài có chữ “agent” trong tên và liên quan mô hình ngôn ngữ, 48 bài về truy xuất (retrieval) kết hợp LLM. EAAI có 26 và 12 bài tương ứng. Như vậy ESWA nhận nhiều bài agentic hơn hẳn.
- Mình chọn 33 bài sát hướng Agentic AI nhất và đọc abstract trên ScienceDirect. Mọi số liệu dưới đây lấy từ abstract (một vài chỗ lấy từ đoạn giới thiệu hoặc mục hạn chế hiện trên trang xem trước, có ghi rõ). Chưa đọc toàn văn bài nào.
- Phần nhận xét “chỗ hở” và hướng đề tài là suy luận của mình từ các abstract, không phải tác giả nói.
- Một số bài 2026 nằm trong số tạp chí ghi ngày 2027 (bản online ra năm 2026). Trang của bài SSGAD cho thấy EAAI đang có số chuyên đề tên “Agentic AI”; nên kiểm tra lời mời nộp bài của số này.

## 1. Danh sách bài theo chủ đề

### 1.1 Đa tác tử tranh luận, lập luận, giữ niềm tin

**Socratic Elenchus-inspired multi-agent debate** · ESWA 2026 · 10.1016/j.eswa.2026.132208

- Bài toán: ảo giác của LLM; tranh luận đa tác tử hiện có dễ hội tụ vào đồng thuận sai hoặc thành cãi nhau.
- Phương pháp: các tác tử có vai trò cố định, chạy 3 pha: trả lời ban đầu, chất vấn kiểu Socrates lặp lại (soi giả định, làm rõ định nghĩa, gỡ mâu thuẫn), phán quyết cuối.
- Kết quả: chính xác về sự thật tốt hơn các cách tranh luận đa tác tử gần đây, trên cả mô hình mở và thương mại. Abstract không nêu số.
- Hạn chế: không nêu.

**GKMAD: Guided and knowledgeable multi-agent debate for fact verification** · ESWA 2025 · 10.1016/j.eswa.2025.130103

- Bài toán: kiểm chứng thông tin bằng LLM bị ảo giác, thiên lệch, thiếu nhất quán logic.
- Phương pháp: tranh luận có dẫn dắt bằng prompt cấu trúc, đưa tri thức ngoài vào tranh luận, sinh lời khuyên từ kết quả tranh luận, rồi xác minh bằng bằng chứng truy xuất.
- Dữ liệu: FOLK (lấy từ HoVER, FEVEROUS, SciFact-Open), 7 tác vụ.
- Kết quả: Macro-F1 vượt các phương pháp mạnh nhất, không nêu số.

**MAME: Diversity-driven reasoning qua thuộc tính xã hội** · EAAI 2025 · 10.1016/j.engappai.2025.113126

- Bài toán: lỗi lập luận tích tụ và các tác tử hội tụ vào cùng đáp án sai qua nhiều vòng.
- Phương pháp: phản hồi nhóm theo lý thuyết ra quyết định tập thể (ma trận tin cậy động, điểm tin cậy đáp án) và gán thuộc tính xã hội khác nhau cho từng tác tử để tăng đa dạng góc nhìn.
- Dữ liệu: Qwen2.5 từ 3B đến 72B, các tác vụ toán, logic, thường thức.
- Kết quả: tăng tới 24,05% (toán), 39,1% (logic), 4,94% (thường thức) so với baseline.

**ADMA: giữ nhất quán niềm tin của tác tử bằng lý thuyết quy kết** · ESWA 2026 · 10.1016/j.eswa.2025.129273

- Bài toán: trong mô phỏng xã hội, tác tử LLM dễ bị ngữ cảnh kéo lệch khỏi lập trường và mục tiêu ban đầu.
- Phương pháp: vòng lặp sinh, đánh giá theo mục tiêu, quy kết nguyên nhân (yếu tố kiểm soát được và không), rồi điều chỉnh.
- Dữ liệu: DebateArt và bộ ProCon mới công bố; các mô hình Mistral.
- Kết quả: nhất quán niềm tin, sức thuyết phục tốt hơn, chống bị thuyết phục tốt hơn; lợi ích giảm dần khi tăng số vòng.
- Hạn chế (mục hạn chế): tốn tính toán và trễ cao; mới thử trong bối cảnh tranh luận.

**Từ lý thuyết đồng thuận đến tác tử LLM trong đàm phán nhiều vấn đề** · ESWA 2026 · 10.1016/j.eswa.2026.132250

- Bài toán: đàm phán bằng tác tử LLM thiếu bảo đảm ổn định và điều kiện dừng hợp lý.
- Phương pháp: đưa mô hình đạt đồng thuận (chỉ số đồng thuận, luật cập nhật, luật dừng) và logic mờ vào tác tử; so sánh tác tử cập nhật theo cơ chế với tác tử tự phán đoán; GPT-4.1.
- Kết quả: ổn định và công bằng hơn, không nêu số.
- Hạn chế (mục hạn chế): tác tử tự phán đoán vẫn ảo giác nhiều và có “thiên lệch lịch sự”, tức nói là đồng ý nhưng lợi ích thật không đổi, tạo đồng thuận giả.

### 1.2 Tác tử sinh code

**Collaboration between intelligent agents and LLMs for code generation** · ESWA 2025 · 10.1016/j.eswa.2024.126357 (49 trích dẫn, nhiều nhất nhóm này)

- Phương pháp: chia bài toán thành 4 bước (định vai, tối ưu yêu cầu, viết code, review); BART tinh chỉnh để sinh prompt chi tiết cho LLM.
- Dữ liệu: HumanEval, MBPP, LLMSecEval.
- Kết quả: pass@1 tăng 18,9% và 23,2% so với GPT-3.5; tỉ lệ lỗi logic giảm từ 38,2% xuống 19,3%; Secure@1 của GPT-4 từ 48,6% lên 55,3%.

**Learning to coordinate: tác tử điều phối chưng cất tri thức** · ESWA 2026 · 10.1016/j.eswa.2026.134396

- Bài toán: xử lý mọi tác vụ như nhau thì việc dễ bị làm quá tay, việc khó lại thiếu suy luận.
- Phương pháp: tác tử điều phối nhỏ, chưng cất từ mô hình thầy, đoán độ khó rồi chuyển tác vụ vào 1 trong 3 quy trình (gọn, chuẩn, tăng cường); quy trình tăng cường dùng chuỗi suy luận ngược (D-CoT). Có bộ dữ liệu mới Code-PBD.
- Kết quả: pass@1 73,8% (HumanEval), 77,3% (MBPP); giảm 67-70% token so với luôn chạy quy trình tăng cường, đổi lại pass@1 thấp hơn 2,4-3,4 điểm.

**FTDI: tự chữa lỗi có tính ngân sách cho hệ đa tác tử sinh code** · ESWA 2026 · 10.1016/j.eswa.2026.134164

- Bài toán: lỗi nhỏ lan và khuếch đại qua chuỗi tương tác dài; cách phòng hiện có không tính tới ngân sách.
- Phương pháp: bộ kiểm tra trực tuyến đọc log và quỹ đạo, cổng ngân sách, sửa theo tầng, thư viện mẫu sửa lỗi theo loại lấy từ lỗi cũ.
- Dữ liệu: 3 benchmark, 3 kiểu cấu trúc phối hợp, 7 mô hình nền, có tiêm lỗi.
- Kết quả: bền và phục hồi hiệu quả hơn, không nêu số.

**RepoCBench** · ESWA 2026 · 10.1016/j.eswa.2026.133242

- Bài toán: benchmark code hiện nay chủ yếu Python, cấp hàm; chưa có benchmark C cấp kho mã.
- Dữ liệu: 10 dự án C, 200 tác vụ thật, mỗi tác vụ 3 test. Trang ghi lệch nhau: phần nổi bật nói 10 LLM và 3 tác tử, phần giới thiệu nói 11 LLM và 4 tác tử.
- Kết quả: tác tử có lập kế hoạch và dùng công cụ vượt hẳn LLM đứng một mình.

### 1.3 Lập kế hoạch, bộ nhớ, công cụ, chạy trên tài nguyên nhỏ

**TAPE: lập kế hoạch và thực thi thích ứng trong môi trường hạn chế tài nguyên** · ESWA 2025 · 10.1016/j.eswa.2025.129423

- Phương pháp: tác tử phân loại và trả lời nhanh việc dễ; việc khó đi qua truy xuất và xếp hạng công cụ, rồi tác tử lập kế hoạch cập nhật kế hoạch đến khi xong; tinh chỉnh trên dữ liệu truy xuất mô phỏng.
- Kết quả: với hai mô hình 0,5B, tỉ lệ hoàn thành cao hơn 16,3% và 6,4% so với phương pháp chuyên biệt trên 2 bộ dữ liệu (abstract không nêu tên).

**GM-Agent: tác tử lập kế hoạch có bộ nhớ sinh** · EAAI 2025 · 10.1016/j.engappai.2025.110319

- Phương pháp: mô hình thế giới dạng văn bản, bộ nhớ sinh, phần thưởng do LLM chấm LLM và hàm lợi thế toàn cục, xây trên RLHF.
- Dữ liệu: LandWar (trò chơi chiến thuật chuyển thành văn bản).
- Kết quả: bám chỉ dẫn tăng 137,25%; khớp kinh nghiệm người tăng 51,69%; nhiệm vụ chính tăng tới 96,08%.
- Hạn chế (nêu trong abstract): còn kém ở lập luận thường thức khoa học và logic; kém ổn định, có lúc sinh nội dung vô dụng.

**MailRecallAI: bộ nhớ dài hạn lai cho tác tử email** · EAAI 2026 · 10.1016/j.engappai.2026.116845

- Phương pháp: bộ nhớ 3 tầng (SQL, vector, lưu trữ), nạp bộ nhớ chủ động 5 bước, gộp prompt theo ngân sách token.
- Dữ liệu: 500 email tổng hợp, 200 email thật ẩn danh, một phần Enron.
- Kết quả: phân loại email không hơn bản không bộ nhớ (khác biệt không có ý nghĩa thống kê); giảm 95,7% lời gọi tìm bộ nhớ; tỉ lệ thư nháp có căn cứ ngoài lịch sử gần từ 9,3% lên 23,7%; điểm chất lượng do người chấm từ 3,2 lên 4,3/5.
- Hạn chế (nêu trong abstract): dữ liệu vài trăm email; người chấm không làm mù, không đo độ đồng thuận giữa người chấm. Bài này đáng chú ý vì báo cả kết quả âm.

**TS-ReAct: tác tử LLM dùng công cụ phục hồi mạng hạ tầng phụ thuộc lẫn nhau** · ESWA 2026 · 10.1016/j.eswa.2026.132701

- Phương pháp: bộ công cụ có đồ thị tri thức về công cụ, tác tử TS-ReAct chạy trên 8 LLM, bộ tác vụ đánh giá.
- Kết quả: tỉ lệ thành công tới 1,0; so với ReAct thường tăng 82,2% thành công, giảm 88,7% bước thừa.

**BitLoRA: adapter tương thích lượng tử 1,58 bit cho tác tử AI trên thiết bị, học liên kết** · ESWA 2026 · 10.1016/j.eswa.2026.131397

- Phương pháp: BitNet 1,58 bit kết hợp tinh chỉnh adapter; máy khách chỉ gửi cập nhật adapter.
- Kết quả: chính xác hơn mô hình so sánh, giảm từ 85% bộ nhớ GPU trở lên. Abstract không nêu dữ liệu.

**Định tuyến LLM không cần huấn luyện** · ESWA 2026 · 10.1016/j.eswa.2026.135279

- Bài toán: chọn LLM nào trả lời câu hỏi nào để cân chất lượng và chi phí; router học sẵn phải huấn luyện lại khi đổi tập mô hình.
- Phương pháp: kết hợp truy xuất láng giềng gần theo câu hỏi với gộp thông tin từ các mô hình tương quan (kiểu lọc cộng tác).
- Dữ liệu: LLMRouterBench (21 bộ dữ liệu, 33 mô hình), RouterBench.
- Kết quả: 73,08% độ chính xác trung bình; bằng mô hình mạnh nhất nhưng tiết kiệm 49,38% chi phí. Phần gộp gần như không thêm gì khi đủ lịch sử (73,08 so với 73,07), chủ yếu có ích khi mô hình mới ít dữ liệu.

### 1.4 RAG có tác tử và hỏi đáp trên tri thức

**SMARAG: RAG đa tác tử tự quyết cho báo cáo carbon** · ESWA 2026 · 10.1016/j.eswa.2026.133833

- Phương pháp: các tác tử đóng vai giám đốc bền vững, quản lý dự án, phân tích dữ liệu, người viết báo cáo; kho tri thức chạy nội bộ để không lộ dữ liệu; vòng tự kiểm tra và người duyệt cuối; thiết kế theo hướng dẫn AI đáng tin cậy của EU.
- Dữ liệu: báo cáo carbon của hơn 700 trường đại học (theo phần giới thiệu); so với RAG thường, RAG đa tác tử và GPT-4o, DeepSeek R1, Claude-3.5, Gemini-1.5.
- Kết quả: vượt các baseline về chất lượng, độ trung thực, độ liên quan; không nêu số.

**TDR2A: tách câu hỏi, truy xuất, tái tổ chức cho hỏi đáp đồ thị tri thức theo thời gian** · ESWA 2026 · 10.1016/j.eswa.2026.131718

- Phương pháp: tách câu hỏi thời gian thành câu con, truy xuất chú trọng thời gian, tái tổ chức lặp, kiểm tra nhất quán giữa các câu trả lời con.
- Kết quả: vượt baseline trên 2 benchmark, không nêu số.

**MAKES-QA: đa tác tử xây và làm giàu đồ thị tri thức từ bài khoa học** · ESWA 2026 · 10.1016/j.eswa.2026.132156 (truy cập mở, có code)

- Phương pháp: tác tử LLM trích, chuẩn hóa, ghép tri thức vào đồ thị; người dùng hướng dẫn làm giàu; hỏi đáp bằng truy xuất bộ ba.
- Kết quả: không có số; bài thiên về hệ thống công cụ.

**SC-DRAG: “Retrieval is NOT always needed”** · ESWA 2026 · 10.1016/j.eswa.2026.133921

- Bài toán: RAG động truy xuất bừa làm tốn chi phí và thêm nhiễu.
- Phương pháp: sinh từng câu, ước lượng độ tự tin của câu; tự tin cao thì đi tiếp, vừa thì tự sửa, thấp thì tự đặt truy vấn và truy xuất; chạy được với mô hình hộp đen.
- Dữ liệu: StrategyQA, 2WikiMultiHopQA, HotpotQA.
- Kết quả: cân bằng chính xác và hiệu quả tốt hơn, ít truy xuất thừa. Phần giới thiệu thừa nhận lợi ích thay đổi theo họ mô hình.

### 1.5 An toàn và độ tin cậy của tác tử

**DSRM: tấn công đầu độc bộ nhớ tác tử RAG** · EAAI 2026 · 10.1016/j.engappai.2026.113968

- Phương pháp: tạo “quyết định” giả trông như kinh nghiệm cũ, có lập luận thuyết phục, cài vào kho tri thức để tác tử chọn công cụ của kẻ tấn công.
- Dữ liệu: Agent Security Bench (50 tác vụ, 10 lĩnh vực).
- Kết quả: tỉ lệ thành công cao, chạy được trên nhiều bộ truy xuất và mô hình; các cách phát hiện đã thử hầu như không bắt được. Abstract nhấn mạnh còn thiếu cách phòng thủ.

**SEL: tách ý định khỏi thực thi, phòng thủ nhiều lớp cho hệ đa tác tử** · ESWA 2026 · 10.1016/j.eswa.2026.133781

- Bài toán: để LLM tự điều phối giao thức danh tính và bảo mật thì tỉ lệ hoàn thành có lúc chỉ 4%.
- Phương pháp: LLM chỉ hiểu ý định; lớp thực thi bảo mật là mã tất định; thêm cổng chính sách tất định sau bước LLM.
- Dữ liệu: bộ mô phỏng, 23 thí nghiệm, 16 kiểu tấn công, Gemini 2.5 Flash, Claude Sonnet 4, GPT-4o-mini.
- Kết quả: SEL đúng 99%, không bị vượt qua lần nào; các baseline chỉ 0-80%. GPT-4o-mini bị lừa bởi 66,7% tiêm lệnh gián tiếp, cổng tất định chặn 100%.

**IBC: quy trách nhiệm lỗi trong hệ đa tác tử bằng nhất quán ý định và hành vi** · ESWA 2026 · 10.1016/j.eswa.2026.133044

- Phương pháp: một tác tử dựng lại ý định từ log (dựa trên lý thuyết tâm trí), một tác tử so ý định với hành vi để chỉ ra tác tử và bước gây lỗi; không cần nhãn lỗi.
- Dữ liệu: Who&When (các hệ đa tác tử chạy trên GAIA, AssistantBench).
- Kết quả: độ chính xác cấp bước tăng tới 55% (tương đối).

**Sàng lọc và cấp quyền trước rủi ro tiêm lệnh qua công cụ** · ESWA 2026 · 10.1016/j.eswa.2026.134910 (truy cập mở, có code)

- Phương pháp: hộp cát 7 công cụ giả lập; so sánh không phòng thủ, chỉ sàng lọc câu hỏi, cổng tất định ở mức lời gọi công cụ, bộ sàng lọc học được.
- Dữ liệu: TinyLlama-1.1B, Phi-3.5-mini, Mistral-7B; 3.735 lần sinh.
- Kết quả: cổng tất định chặn 363/365 lời gọi nguy hiểm và giữ 398/630 tác vụ hợp lệ; chỉ sàng lọc câu hỏi thì còn 20/630. Bộ sàng lọc học được bắt nhầm 67/70 tác vụ vô hại có dùng công cụ.
- Hạn chế (nêu trong abstract): hộp cát giả lập, chỉ mô hình mở nhỏ; nhánh tiêm lệnh gián tiếp quá ít sự kiện để kết luận.

### 1.6 Ứng dụng theo ngành

**CDAFlow: quy trình agentic cho quyết định lâm sàng** · ESWA 2026 · 10.1016/j.eswa.2026.131806

- Phương pháp: máy trạng thái hữu hạn mô hình hóa quy trình khám (phân loại, xét nghiệm, chẩn đoán, điều trị); lọc tri thức 2 bước (truy xuất rồi đổi thành luật logic, giữ phần khớp bệnh nhân); bộ nhớ dài và ngắn hạn.
- Dữ liệu: ClinicalBench, 1.500 ca, 24 khoa.
- Kết quả: hơn phương pháp nhóm chuyên gia tốt nhất 2,89% và tác tử đơn tốt nhất 3,35%.
- Hạn chế (mục hạn chế): dữ liệu bán cấu trúc, chưa có quy trình phi tuyến như cấp cứu hay quay lui.

**CARE: động cơ lập luận lâm sàng** · ESWA 2026 · 10.1016/j.eswa.2026.131476

- Phương pháp: truy xuất, chẩn đoán sơ bộ, chẩn đoán cuối, kiểm tra lại khi độ tự tin thấp; dùng CARE sinh dữ liệu rồi huấn luyện SFT và GRPO (DARE).
- Dữ liệu: 2.000 ca thật, 15 nhóm bệnh bụng; 12 bác sĩ đánh giá.
- Kết quả: gần mức các mô hình đóng hàng đầu, kể cả ngoài miền; không nêu số.

**PenExpert: đa tác tử kết hợp LLM và hệ chuyên gia cho kiểm thử xâm nhập tự động** · ESWA 2026 · 10.1016/j.eswa.2026.133284

- Phương pháp: ma trận năng lực dựa trên MITRE ATT&CK để lập kế hoạch, RAG cho câu lệnh khai thác, quản lý trạng thái tác vụ; chia tác tử theo miền việc.
- Dữ liệu: AutoPenBench, Vulnhub, mạng nhiều tầng tự dựng.
- Kết quả: hoàn thành tác vụ con tăng 7-123% tùy kịch bản.
- Hạn chế (mục thảo luận): LLM chung vẫn chưa tự lập được chiến lược phức tạp.

**UFA: tác tử điều tra vi phạm bay UAV** · ESWA 2026 · 10.1016/j.eswa.2026.132859

- Bài toán: bay UAV trái phép; log bay nhiều định dạng, quy định thay đổi, cần chuỗi bằng chứng giải thích được.
- Phương pháp: tác tử nhiều mô-đun (đọc log bay, hiểu địa lý, đối chiếu quy định), RAG trên kho quy định UAV, chuỗi suy luận phân cấp để gọi mô-đun, LoRA trên 7 LLM mở.
- Dữ liệu: hơn 200 log bay thật (theo phần giới thiệu).
- Kết quả: độ chính xác 99,2%, F1 0,971; thời gian một vụ từ 945 giây xuống 42,5 giây.

**SIMAS: đa tác tử tự cải thiện cho trích xuất thông tin đa phương thức không cần nhãn** · ESWA 2026 · 10.1016/j.eswa.2026.132010

- Phương pháp: tác tử chọn ví dụ theo thực thể, tác tử tự gán nhãn bằng tranh luận và trọng tài, tác tử dự đoán bằng sinh code.
- Kết quả: tốt nhất ở chế độ không nhãn trên 6 benchmark, vượt mô hình có huấn luyện trên 3 benchmark.

**Hệ đa tác tử LLM phân tích đánh giá sản phẩm đa ngôn ngữ** · ESWA 2026 · 10.1016/j.eswa.2026.134388 (truy cập mở)

- Phương pháp: 6 tác tử (truy xuất và lưu SQL, dịch, gán chủ đề, gắn nhãn ngữ nghĩa, suy luận có căn cứ, vẽ biểu đồ).
- Kết quả: 24/36 câu hỏi thành công so với 14/36 của pipeline thường (p khoảng 0,021); thử 5 ngôn ngữ trên MARC.
- Hạn chế (nêu trong bài): pipeline thường vẫn nhanh và rẻ hơn; chưa thử khác miền.

**Trợ lý phân tích quy trình (process mining) dạng agentic** · ESWA 2026 · 10.1016/j.eswa.2026.133347 (truy cập mở)

- Phương pháp: phân loại câu hỏi phân tích quy trình, LLM sinh code Python vẽ biểu đồ, chấm bằng LLM-as-judge và tỉ lệ lỗi biểu đồ.
- Kết quả: GPT-4.1 đạt 8,18/10, tỉ lệ lỗi biểu đồ 25%; yếu với thư viện chuyên ngành như PM4Py.

**SSGAD: khung quyết định agentic bảo đảm an toàn nghiêm ngặt** · EAAI 2026 · 10.1016/j.engappai.2026.116616 (thuộc số chuyên đề Agentic AI của EAAI)

- Lưu ý: bài này là học tăng cường an toàn cho lập lịch biên, không dùng LLM. Cho thấy EAAI hiểu “agentic” rộng hơn LLM.
- Kết quả: thành công 84,6%, vi phạm ràng buộc 9,8% trong kịch bản tải nặng.

### 1.7 Tổng quan và NLP tiếng Việt

**AgentAI: tổng quan về tác tử tự trị trong AI phân tán cho Công nghiệp 4.0** · ESWA 2025 · 10.1016/j.eswa.2025.128404 (181 trích dẫn theo OpenAlex)

- Phân loại ứng dụng tác tử trong Công nghiệp 4.0 theo mức tự trị, mở rộng sang 5.0 và 6.0. Nên đọc để viết phần tổng quan.

**ViANLI và NLIMoE: suy luận ngôn ngữ tự nhiên đối kháng tiếng Việt** · ESWA 2026 · 10.1016/j.eswa.2025.130109

- Nhóm UIT, ĐHQG TP.HCM. Bộ dữ liệu hơn 10.000 cặp, công khai.
- Kết quả: XLM-R Large chỉ đạt 45,5%; mô hình đề xuất 47,3%. Cho thấy ESWA nhận bài bộ dữ liệu tiếng Việt.

Ngoài ra có bài tổng quan NLP tiếng Việt (ESWA 2026, 10.1016/j.eswa.2026.132696) và ViTextVQA (ESWA 2025, 10.1016/j.eswa.2025.130839); mình chưa đọc abstract hai bài này.

### 1.8 Bài liên quan mới đọc tên, chưa đọc abstract

- ResiLight: MARL có LLM giám sát cho đèn giao thông · ESWA · 10.1016/j.eswa.2026.135088
- CCMA: đa tác tử LLM cho xe tự lái nhập làn · ESWA 2025 · 10.1016/j.eswa.2025.127717
- Tác tử LLM cho bảo trì phòng ngừa (Agentic AI) · ESWA 2026 · 10.1016/j.eswa.2026.131767
- Power ops agent cho vận hành trạm biến áp · ESWA 2026 · 10.1016/j.eswa.2026.131965
- Tấn công đảo ngược ưu tiên lên LLM-as-a-Judge · ESWA 2026 · 10.1016/j.eswa.2026.133992
- AgentAttack: tác tử LLM tấn công hệ gợi ý · ESWA 2026 · 10.1016/j.eswa.2026.131163
- Agentic SABRE: phát hiện ransomware · ESWA 2026 · 10.1016/j.eswa.2026.133558
- CogTrust: đánh giá độ tin cậy động trong hệ đa tác tử · ESWA 2026 · 10.1016/j.eswa.2026.131535
- Grounding LLM tree planning cho tác tử hiện thân · ESWA 2026 · 10.1016/j.eswa.2026.133107
- MCQsAgent: sinh câu trắc nghiệm đa tác tử · ESWA 2026 · 10.1016/j.eswa.2026.132876
- Định tuyến kinh nghiệm qua đồ thị tri thức cho tác tử phân tích tai nạn hàng hải · ESWA 2026 · 10.1016/j.eswa.2026.134849
- Multi-agent role-playing phân loại tweet khủng hoảng · ESWA 2026 · 10.1016/j.eswa.2026.131325
- CPA-RAG: đầu độc RAG ngầm · ESWA 2026 · 10.1016/j.eswa.2026.134465
- LLM-confidence reranker cho RAG · ESWA 2026 · 10.1016/j.eswa.2026.131627
- Generative agent-based modeling phát hiện mối đe dọa nội bộ · EAAI 2025 · 10.1016/j.engappai.2025.111343
- LLM4CGDS: tác tử đơn giản hóa văn bản tiếng Trung theo cấp độ · EAAI 2026 · 10.1016/j.engappai.2026.113905
- Đa tác tử LLM cho mô phỏng đa pha và chỉnh tham số · EAAI 2026 · 10.1016/j.engappai.2026.116856
- Đa tác tử dự báo năng lượng chạy nội bộ · EAAI 2026 · 10.1016/j.engappai.2026.115728
- Verification-gated agentic governance cho hệ nhiều robot công nghiệp · EAAI 2026 · 10.1016/j.engappai.2026.116216
- MAVREN: triển khai VLM trên UAV tài nguyên hạn chế cho tìm kiếm cứu nạn · EAAI 2025 · 10.1016/j.engappai.2025.112498

## 2. Xu hướng chung và chỗ còn trống

### Xu hướng

1. Đa tác tử chia vai là dạng phổ biến nhất. Gần như mọi bài ứng dụng đều chia việc cho các tác tử đóng vai (người phân tích, người viết, người kiểm tra) và có một vòng tự kiểm tra.
2. Hai tạp chí thích bài “đưa agentic vào một bài toán ngành” có dữ liệu thật: y tế, an ninh mạng, năng lượng, carbon, UAV, process mining. Các bài này thường kết hợp RAG, đồ thị tri thức và luật chuyên ngành.
3. Năm 2026 nổi lên mảng độ tin cậy và an toàn của tác tử: đầu độc bộ nhớ, tiêm lệnh qua công cụ, quy trách nhiệm lỗi, tự chữa lỗi. Năm 2025 gần như chưa có.
4. Hiệu quả chi phí được quan tâm: mô hình nhỏ (0,5B), định tuyến theo độ khó, lượng tử 1,58 bit, chỉ truy xuất khi cần.
5. Cách tiếp cận “lai”: LLM lo phần hiểu, phần quyết định quan trọng giao cho mã tất định, luật hoặc máy trạng thái (SEL, CDAFlow, PenExpert, cổng tất định ở bài tiêm lệnh qua công cụ).

### Chỗ còn trống (suy luận của mình từ abstract)

- Chi phí của tranh luận đa tác tử: các bài tranh luận (Socratic, GKMAD, MAME, ADMA) đều chạy nhiều vòng cho mọi câu hỏi. ADMA tự nhận tốn tính toán và trễ. Chưa bài nào trong nhóm này quyết định khi nào cần tranh luận, trong khi SC-DRAG đã làm việc tương tự cho truy xuất.
- Đồng thuận giả: bài đàm phán phát hiện tác tử “nói đồng ý nhưng không đổi lập trường”. Các bài tranh luận chưa đo hiện tượng này.
- Phát hiện lỗi và sửa lỗi đang tách rời: IBC chỉ ra tác tử và bước gây lỗi nhưng không sửa; FTDI sửa nhưng dựa trên log và mẫu lỗi cũ. Chưa thấy bài nào nối hai bước.
- Phòng thủ cho bộ nhớ tác tử: DSRM cho thấy cách phát hiện hiện có gần như thất bại; MailRecallAI cho thấy bộ nhớ chưa chắc giúp quyết định. Chưa có bài phòng thủ bộ nhớ trên hai tạp chí này.
- Đánh giá còn mỏng: nhiều abstract không có số; benchmark code vẫn là HumanEval, MBPP đã gần bão hòa; nhiều bài chỉ vài trăm mẫu hoặc mô phỏng.
- Ngôn ngữ ngoài tiếng Anh và tiếng Trung gần như vắng trong mảng agentic. Tìm “Vietnamese” trên cả hai tạp chí từ 2025 chỉ ra các bài NLP cổ điển (NLI, phân tích cảm xúc, VQA), không có bài tác tử nào.

## 3. Các hướng đề tài đề xuất

### Hướng A: Điều phối đa tác tử theo ngân sách cho mô hình mở cỡ nhỏ chạy nội bộ (đã đông, nên thu hẹp như mục A’ bên dưới)

- Ý tưởng: một bộ điều phối nhẹ quyết định với mỗi tác vụ: dùng một tác tử hay nhiều tác tử, có tranh luận hay không, gọi mô hình nào, dựa trên độ khó dự đoán và ngân sách token. Khi lỗi thì sửa theo tầng.
- Cải tiến so với: bài tác tử điều phối chưng cất (134396) chỉ làm cho sinh code và cần mô hình thầy; TAPE (129423) chỉ thử 2 bộ dữ liệu; FTDI (134164) không định tuyến theo độ khó; bài định tuyến không huấn luyện (135279) chỉ chọn mô hình, không chọn cấu trúc phối hợp.
- Dữ liệu và tài nguyên: HumanEval, MBPP, một benchmark dùng công cụ, một benchmark hỏi đáp nhiều bước (HotpotQA hoặc StrategyQA); các mô hình mở 1-8B (Qwen, Llama) chạy trên 1-2 GPU; đo pass@1, độ chính xác, token, độ trễ.
- Độ khả thi: cao. Toàn bộ dữ liệu công khai, baseline có sẵn, kết quả đo được rõ (đường cong chính xác theo chi phí). Hợp với kinh nghiệm hạ tầng LLM tự dựng của bạn.
- Lý do mình chọn: chỉ cần dữ liệu công khai, so sánh được trực tiếp với 3-4 bài ESWA vừa đăng, và cả hai tạp chí đều đang nhận chủ đề hiệu quả chi phí.

### Kiểm tra độ đông của hướng A (Dec 17, 2026)

Kết luận: dạng tổng quát của hướng A đã rất đông ở hội nghị lớn và arXiv; chỉ nên làm nếu thu hẹp vào chi phí triển khai thật trên GPU nội bộ và một bài toán ứng dụng.

Số bài có chữ “routing” trong tên và liên quan LLM theo OpenAlex: 15 (2023), 96 (2024), 432 (2025), khoảng 2.580 (2026). Con số có lẫn bài định tuyến mạng, chỉ dùng để thấy tốc độ tăng.

Các công trình gần nhất mình đã đọc trang:

| Công trình | Bộ điều phối chọn gì | Chi phí tính bằng | Kết quả chính |
| --- | --- | --- | --- |
| [MeterRouter](https://arxiv.org/html/2611.34327), arXiv 11/2026 | Vai trò, mô hình, cạnh nối từng tác tử, khi nào dừng; ngân sách riêng từng câu hỏi | Tiền | Chính xác ngang hệ đa tác tử mạnh nhất, rẻ hơn 82% so với router mạnh nhất |
| [DAAO](https://arxiv.org/html/2509.11079), WWW 2026 | Độ sâu quy trình, toán tử (CoT, tranh luận, tự sửa...), LLM cho từng toán tử, theo độ khó | Tiền API | Trung bình 83,26% trên 5 benchmark (MasRouter 80,66%); chi phí suy luận khoảng 41% MasRouter |
| [AgentBalance](https://arxiv.org/html/2512.11426), arXiv 12/2025 | Chọn mô hình trước, cấu trúc sau, theo độ khó và ngân sách | Token và độ trễ ước từ số tham số | Hơn tới 10% khi cùng token, 22% khi cùng độ trễ |
| [Lập lịch đa tác tử trên GPU không đồng nhất](https://arxiv.org/html/2609.03335v1), arXiv 9/2026 | Chỉ nạp, đặt và xếp thứ tự mô hình trên GPU; cấu trúc tác tử giữ cố định | Thời gian GPU | Giảm tổng thời gian tới 36,8%; chờ mô hình sẵn sàng chiếm 77,3-85,5% thời gian chờ |

Ngoài ra các bài trên còn so với MasRouter, MaAS, AFlow, AgentPrune, G-Designer, FrugalGPT, và có bài “Learning How Much to Collaborate: Difficulty-Aware Topology Selection for Multi-Agent Code Generation” (arXiv 9/2026) rất sát bài 134396 trên ESWA; mình chưa đọc được bài này. Đã có cả [bài tổng quan riêng về định tuyến và nối tầng mô hình](https://arxiv.org/html/2603.04445).

Đã bị làm kỹ: chọn mô hình theo độ khó, chọn cấu trúc tác tử theo câu hỏi, cân độ chính xác với tiền hoặc token, đánh giá trên MMLU, GSM8K, MATH, HumanEval, MBPP, GAIA.

Còn trống (suy luận của mình, chưa tìm hết):

- Chi phí khi tự chạy mô hình: các router tính bằng tiền API hoặc token; bộ nhớ GPU, thời gian nạp và đổi mô hình mới chỉ có bài lập lịch xử lý, và bài đó không đổi cấu trúc tác tử.
- Bài toán ứng dụng thật: bài tổng quan ghi việc đánh giá router còn non, các kết quả khó so với nhau, khả năng dùng cho nhiều ứng dụng còn mở.
- Độ bền: đã có bài tấn công và phòng thủ cho router chọn một mô hình (Rerouting LLM Routers, RerouteGuard); với router đa tác tử mình chưa thấy.

### Hướng A’: điều phối đa tác tử theo chi phí triển khai thật trên GPU nội bộ

- Ý tưởng: bộ điều phối chọn cấu trúc tác tử và mô hình cho từng việc, nhưng hàm chi phí tính bộ nhớ GPU, thời gian nạp và đổi mô hình, hàng đợi khi nhiều người dùng cùng lúc, thay cho tiền API.
- Đánh giá: 2-3 benchmark chung (để so với DAAO, AgentBalance, MeterRouter) cộng một quy trình ứng dụng thật, ví dụ phân tích dữ liệu bay UAV hoặc hỏi đáp tài liệu kỹ thuật (nối với hướng D).
- Vì sao hợp ESWA, EAAI: hai tạp chí nhận bài hệ thống có bối cảnh triển khai và số đo thực tế; bài 134396 và TAPE trên ESWA là ví dụ.
- Rủi ro: mảng này đi rất nhanh, có thể có người làm trước trong 2027. Trước khi bắt tay, cần đọc kỹ MeterRouter, AgentBalance, DAAO và bài chọn cấu trúc cho sinh code ở trên.

### Kiểm tra độ đông của hướng B và D (Dec 17, 2026)

Kết luận: hướng B đã có người làm đúng ý tưởng nên bỏ; hướng D đang tăng nhanh nhưng góc “dữ liệu bay thật, cổng an toàn tất định, mô hình chạy nội bộ” còn trống, nên chọn D và đưa A’ vào làm một phần của hệ.

**Hướng B.** Số bài có chữ “attribution” trong tên và liên quan lỗi đa tác tử LLM theo OpenAlex: 6 (2024), 30 (2025), 292 (2026).

| Công trình | Làm gì | Kết quả chính |
| --- | --- | --- |
| [Who&When](https://arxiv.org/abs/2505.00212), ICML 2025 | Đặt ra bài toán và benchmark quy trách nhiệm lỗi | Benchmark gốc mà IBC trên ESWA dùng |
| [AgentDebugX](https://arxiv.org/html/2607.18754v1), arXiv 7/2026 | Vòng phát hiện, quy lỗi, sửa, chạy lại; mã nguồn mở | Who&When: đúng tác tử và bước 28,8% (baseline 21,7%); GAIA: sửa 13/73 ca lỗi, độ chính xác 55,8% lên 63,6% |
| [Repair or Resample?](https://www.alphaxiv.org/abs/2608.25920), arXiv 8/2026 | Kiểm tra cách sửa có thật sự sửa hay chỉ nhờ chạy lại ngẫu nhiên; bộ 536 quỹ đạo lỗi có nhãn | Can thiệp đúng chỗ sửa 20,15% ca lỗi; chạy lại cả chuỗi chỉ 6,90% |

Ngoài ra còn AgentTracer (ICLR 2026), Who&When Pro, CoLFA, mô hình lan truyền lỗi và một benchmark quy lỗi riêng (mình chỉ đọc tên). Ý “quy lỗi rồi chỉ sửa từ bước đó” mà mình đề xuất ở hướng B đã được hai bài trên làm và đo.

**Hướng D.** Số bài có chữ “UAV” trong tên và liên quan tác tử LLM theo OpenAlex: 101 (2023), 123 (2024), 268 (2025), 644 (2026); con số có nhiễu.

| Công trình | Làm gì | Giới hạn |
| --- | --- | --- |
| [PEACE](https://arxiv.org/html/2606.00104), Đại học Bern | LLM lập kế hoạch một lần, thực thi qua ROS 2 và MAVLink; lớp an toàn tất định kẹp độ cao và chặn ra ngoài vùng bay | Chỉ mô phỏng PX4 và Gazebo, 108 câu lệnh, không có số đo thành công; tác giả gọi là sơ bộ |
| UFA, ESWA 2026 (mục 1.6) | Điều tra vi phạm bay từ log thật | Làm sau khi bay, không can thiệp nhiệm vụ |
| [Tổng quan LLM điều phối UAV](https://arxiv.org/pdf/2610.09466), arXiv 10/2026 | Phân loại 4 kiểu điều phối nhiệm vụ UAV bằng LLM | Ghi rõ còn thiếu: kiểm tra bằng bộ xác minh không dùng LLM, triển khai nội bộ hoặc trên máy bay, đánh giá theo mức thỏa ràng buộc |

Theo phần mình đọc, bài tổng quan không bàn tới phân tích log bay thật; nó còn nêu “điều phối nhiều LLM ở biên” là hướng tương lai, khớp với A’.

### Đề xuất sau khi kiểm tra

Gộp D và A’ thành một bài: hệ đa tác tử chạy mô hình mở trên GPU nội bộ, đọc kế hoạch bay và log bay thật, kiểm tra tuân thủ, đề xuất kế hoạch; mọi lệnh có rủi ro đi qua cổng tất định; bộ điều phối chọn cấu trúc và mô hình theo chi phí GPU thật.

- So với PEACE: dữ liệu thật thay mô phỏng, có số đo định lượng.
- So với UFA: can thiệp trước và trong nhiệm vụ, không chỉ điều tra sau.
- So với DAAO, AgentBalance, MeterRouter: chi phí GPU nội bộ thay tiền API, đánh giá trên bài toán ứng dụng.
- Hợp EAAI hơn ESWA vì thiên về ứng dụng kỹ thuật; có thể nhắm số chuyên đề Agentic AI.
- Điều kiện: cần công ty cho phép dùng và công bố dữ liệu bay (có thể ẩn danh hoặc chỉ công bố số liệu tổng hợp). Nếu không được, có thể dùng log bay công khai cộng mô phỏng PX4, nhưng điểm mạnh dữ liệu thật sẽ giảm.

### Khi không dùng được dữ liệu bay của công ty (cập nhật 17/12/2026)

Công ty không cho dùng dữ liệu bay, nên mình tìm dữ liệu công khai thay thế. Kết quả: vẫn có đủ log bay thật công khai, nhưng chỉ cho phần **chẩn đoán sau chuyến bay**. Phần lập kế hoạch bay có cổng an toàn thì chỉ còn mô phỏng, trùng với PEACE.

**Dữ liệu công khai dùng được**

| Bộ dữ liệu | Nội dung | Ghi chú |
| --- | --- | --- |
| UAV-SEAD (arXiv 2602.13900, 2/2026) | 1.396 log bay thật PX4, hơn 52 giờ bay, 4 loại bất thường ước lượng trạng thái | Trang arXiv không ghi giấy phép, cần kiểm tra trước khi dùng |
| RflyMAD (arXiv 2311.11340) | 5.629 ca: 2.566 SIL, 2.566 HIL, 497 bay thật; 11 loại lỗi; có file ULog; khoảng 114 GB | Mã nguồn mở, có bộ công cụ đi kèm |
| ALFA (CMU, IJRR 2021) | 47 chuyến bay thật cánh cố định, 8 loại lỗi động cơ và bề mặt điều khiển | Nhỏ, dùng làm bài kiểm tra phụ |
| Bộ 192 ca sự cố từ diễn đàn PX4 và ArduPilot (2026) | 109 ca PX4, 83 ca ArduPilot, mỗi ca có triệu chứng và nguyên nhân do chuyên gia xác định | Là bài viết diễn đàn, không phải file log; cần xem bao nhiêu ca có kèm log |
| Kho log công khai logs.px4.io | Log ULog người dùng tải lên công khai | Không có nhãn, dùng để thử trên dữ liệu thực tế |

**Bài cạnh tranh trực tiếp với góc chẩn đoán log**

| Bài | Làm gì | Còn thiếu |
| --- | --- | --- |
| HS-AeroTS (Drones, MDPI, 15/12/2026) | LightGBM phát hiện và phân loại bất thường trên UAV-SEAD, xếp hạng module phần mềm bằng SHAP; Macro-F1 đầu cuối 0,5962; bộ phát hiện chỉ bắt được 55,39% cửa sổ bất thường | Không dùng LLM, không giải thích bằng lời, chưa kiểm chứng module trên chuyến bay thật |
| Post-Flight UAV Root-Cause Diagnosis with LLMs (2026) | RAG theo luồng diễn đàn với GPT-4.1-mini; Hit@1 43,69% so với 33,01% khi chỉ dùng LLM | Chỉ đọc văn bản, không đọc tín hiệu trong log; dùng mô hình đóng |
| Impossible Mission Finder (HUST và UIUC, 2026) | 3 tác tử LLM tìm lỗi logic PX4 và ArduPilot trong mô phỏng; tác tử đọc log F1 0,81 (GPT-OSS-120B); 105 lỗi mới | Chỉ mô phỏng; LLM tự phán đúng sai nên 40/147 cảnh báo là sai, phải có người kiểm lại |
| Công cụ cá nhân trên GitHub (flight-log-copilot, px4-log-analysis, flightspect) | LLM đọc và giải thích log PX4 | Không có đánh giá, không phải bài báo |

**Hướng D’ (thay cho D gộp A’ khi không có dữ liệu công ty)**

Hệ đa tác tử chạy mô hình mở trên máy nội bộ để chẩn đoán sự cố sau chuyến bay từ log ULog. Mỗi kết luận của LLM phải được một công cụ phân tích tín hiệu tất định xác nhận (rung, EKF, GPS, pin, độ bám lệnh) trước khi đưa ra; bộ điều phối chọn mô hình nhỏ hay lớn theo chi phí GPU thật (phần A’).

- So với HS-AeroTS: thêm giải thích bằng lời và nguyên nhân, so trực tiếp trên cùng UAV-SEAD.
- So với bài RAG diễn đàn: đọc cả tín hiệu log chứ không chỉ văn bản, dùng mô hình mở chạy nội bộ.
- So với Impossible Mission Finder: dùng công cụ tất định xác nhận thay cho để LLM tự phán, nhắm giảm cảnh báo sai; chạy trên log bay thật.
- Đánh giá: UAV-SEAD và phần bay thật của RflyMAD cho phát hiện và phân loại; bộ 192 ca diễn đàn cho tìm nguyên nhân; ALFA để thử trên máy bay cánh cố định; đo thêm chi phí GPU và thời gian mỗi log.

Độ mới giảm so với khi có dữ liệu công ty, vì ai cũng tải được các bộ này và HS-AeroTS vừa ra trên UAV-SEAD. Bù lại, dùng dữ liệu chung làm kết quả so sánh được và lặp lại được, điểm reviewer ESWA và EAAI hay hỏi. Góc LLM có công cụ xác nhận trên log bay thật vẫn chưa thấy bài nào làm.

**Việc cần kiểm tra trước khi chọn**

- Giấy phép và cách tải UAV-SEAD.
- Trong 192 ca diễn đàn, bao nhiêu ca có kèm file log thật.
- Đọc toàn văn HS-AeroTS và bài RAG diễn đàn để lấy số liệu so sánh chính xác.

### Xét lại toàn bộ: hướng nào khả thi trên Colab, có đóng góp thật và so được với SOTA (cập nhật 17/12/2026)

Tiêu chí: chạy được trên Colab (suy luận mô hình mở đến khoảng 20B, không cần huấn luyện RL lớn); có benchmark công khai mà các bài SOTA đã báo số, để đặt kết quả cạnh bảng của họ; chỗ trống được xác minh, không chỉ đoán.

**Kết quả kiểm tra hướng C (tranh luận có cổng độ tự tin): bỏ.** Đã có Debate Only When Necessary (arXiv 2504.05047) và Efficient Multi-Agent Reasoning via Confidence-Guided Adaptive Debate (arXiv 2610.16343) làm đúng ý tưởng; CONSENSAGENT và The Cost of Consensus đã đo đồng thuận giả. OpenAlex có 3.599 bài nhắc “multi-agent debate” trong năm 2026.

**Hướng E’ (mình đề xuất nhất): tác tử tìm kiếm sâu xuyên ngôn ngữ cho tiếng Việt**

Vì sao có chỗ trống:

- Cross-Lingual BrowseComp-Plus (XBCP, arXiv 2606.15345, 6/2026) đo 12 ngôn ngữ, không có tiếng Việt. Track MAST tại FIRE 2026 (Waterloo, Microsoft Research) đo 21 ngôn ngữ, cũng không có tiếng Việt.
- XBCP cho thấy lỗ hổng nằm ở khâu tìm bằng chứng: với Qwen3.6-35B-A3B và Qwen3-Embedding-8B, độ chính xác tiếng Anh 42,86% nhưng nhóm ngôn ngữ ít tài nguyên chỉ 10,87%; độ phủ bằng chứng 49,20% so với 18,00%; khi đưa sẵn bằng chứng đúng thì vẫn đạt 92,86% so với 87,32%.
- Phía tiếng Việt mới có ViHERMES (2/2026, hỏi đáp đa bước về quy định y tế, không phải tác tử) và ViRE (EACL 2026, truy xuất một bước; BM25 lai với embedding là ổn định nhất).

Ý tưởng bài:

- Bộ dữ liệu: mở rộng BrowseComp-Plus (830 câu hỏi, khoảng 100 nghìn tài liệu tiếng Anh, giấy phép MIT) sang tiếng Việt theo đúng giao thức XBCP và MAST, thêm một biến thể câu hỏi viết không dấu. Dịch bằng mô hình mở, bạn kiểm tay tập kiểm tra.
- Phương pháp: bộ điều khiển tìm kiếm hai ngôn ngữ cho tác tử. Tác tử phục hồi dấu khi câu hỏi không dấu, sinh truy vấn song song tiếng Việt và tiếng Anh, gộp kết quả BM25 với embedding bằng RRF, rồi kiểm tra bằng chứng đã đủ chưa trước khi trả lời. Nhắm thẳng vào khâu tìm bằng chứng mà XBCP chỉ ra là điểm yếu.
- So sánh: dùng lại đúng tác tử và bộ truy xuất của XBCP (GPT-OSS-20B, BM25, Qwen3-Embedding-4B, multilingual-e5-large) và các độ đo của họ (độ chính xác, độ phủ bằng chứng, số lần gọi tìm kiếm), nên số liệu đặt cạnh bảng XBCP và bảng xếp hạng MAST được.
- Tài nguyên: chỉ suy luận. Mô hình 8B chạy được trên T4 miễn phí; tác tử 20B cần L4 hoặc A100 của Colab Pro. Có thể chạy một tập con 200 đến 300 câu nếu thiếu giờ máy.
- Đóng góp: bộ dữ liệu tiếng Việt đầu tiên cho tác tử tìm kiếm sâu, phân tích riêng ảnh hưởng của văn bản không dấu, và phương pháp cải thiện có số so với SOTA. Hợp ESWA hơn EAAI.

Rủi ro: XBCP hoặc MAST có thể thêm tiếng Việt trong năm 2027, nên cần làm nhanh; reviewer có thể cho là “chỉ đổi ngôn ngữ” nếu phần phương pháp không tăng điểm rõ; dữ liệu câu hỏi của BrowseComp-Plus bị mã hoá để chống rò rỉ, cần giữ nguyên quy định này khi công bố bản dịch.

**Hướng dự phòng: phòng thủ đầu độc bộ nhớ tác tử.** Vẫn chạy được trên Colab với Llama-3.1-8B và có benchmark chung (MINJA, AgentPoison, PoisonedRAG trên StrategyQA, MMLU). Chỗ trống: bài 2601.05504 cho thấy để LLM tự chấm độ tin cậy bị qua mặt (Gemini cho 54/82 mục độc điểm tin cậy 1,0). Nhưng mảng này đang tăng rất nhanh (OpenAlex: 73 bài năm 2025, 1.275 năm 2026) và MIND (HKUST, 10/2026) vừa ra, nên rủi ro bị vượt cao hơn E’.

**Hướng D’** (log bay công khai) giữ làm phương án nếu bạn muốn bám mảng UAV.

### Hướng F (mình đề xuất): cải tiến kiến trúc GAAMA cho bộ nhớ dài hạn của tác tử

Bạn muốn lấy một bài SOTA có mã nguồn làm gốc, sửa kiến trúc, rồi so trực tiếp với bản gốc. Mình xét bốn bài gốc:

| Bài gốc | Kết quả nổi bật | Chạy trên Colab | Độ đông |
| --- | --- | --- | --- |
| Search-R1 (RL cho tác tử tìm kiếm) | EM trung bình 0,431 (Qwen2.5-7B) | Nặng: một lần huấn luyện nhỏ cỡ 120-140 USD trên 4 GPU | Rất đông |
| HippoRAG 2 (RAG đồ thị) | Đã có PhaseGraph, G³RAG cải tiến | Cần LLM 70B | Đông |
| A-Mem (NeurIPS 2025) | LoCoMo-10 61,7% (đo theo cách của GAAMA) | Nhẹ | Đã bị nhiều bài vượt |
| GAAMA (2603.27910, mã MIT) | LoCoMo-10 79,1%, HippoRAG 2 78,2%, RAG 74,9%, Mem0 68,6%, A-Mem 61,7% (bản mới nhất của bài) | Nhẹ: GPT-4o-mini và text-embedding-3-small | Ít bài dựa trực tiếp, nhưng từng ý cải tiến đã có bài khác làm (xem mục dưới) |

**Vì sao chọn GAAMA.** Mã MIT có sẵn bộ đánh giá LoCoMo, MemoryArena và kịch bản chạy lại Mem0, A-Mem, HippoRAG 2, MAGMA, nên so cùng điều kiện rất gọn. Bài tự nêu các điểm yếu:

- Trọng số trộn cố định, chỉnh tay: điểm = b(n) × (0,1 × PPR + 1,0 × độ tương đồng), năm loại cạnh có trọng số cố định 0,8 hoặc 0,5. Tác giả ghi rằng học các trọng số này từ phản hồi hoặc theo loại câu hỏi có thể tăng đóng góp của đồ thị.
- Bước sửa GRAFT tăng 0,3 điểm toàn bộ; trong 40 fact nó ghi thêm chỉ 22 fact khớp đáp án.
- Chưa gộp fact mâu thuẫn hay lỗi thời, chưa cập nhật đồ thị tăng dần; chưa thử LongMemEval; chỉ dùng GPT-4o-mini.

**Đối thủ gần nhất phải trích dẫn.** MemORAI (ACL Findings 2026, 2605.01386) đã có PageRank với trọng số cạnh tính theo độ khớp với câu hỏi, nhưng là công thức tính tại chỗ, không học. Điểm LoCoMo-10 là 60,22% (giám khảo GPT-4o) và không so với GAAMA. Vì vậy đóng góp không thể chỉ là “trọng số theo câu hỏi” chung chung, mà phải là phần học được, có kiểm chứng tổng quát hóa.

**Ý tưởng bài (tên tạm GAAMA-Q).** Giữ nguyên đồ thị và cách xây của GAAMA, thay phần truy xuất bằng ba thành phần:

1. Bộ định trọng số học được: một mạng rất nhỏ đọc nhúng câu hỏi và xuất trọng số cho PPR, độ tương đồng và từng loại cạnh (episode, fact, reflection, concept). Huấn luyện trên LongMemEval, kiểm tra trên LoCoMo để tránh học thuộc. Chạy trên Colab T4 trong vài phút.
2. Truy xuất có ý thức thời gian: thêm cạnh thời gian và ưu tiên mốc thời gian khi câu hỏi có yếu tố thời gian, nhắm đúng chỗ GRAFT làm giảm điểm.
3. Cổng từ chối: khi bằng chứng truy xuất yếu thì trả lời không có thông tin, nhắm loại câu hỏi đối kháng của LoCoMo.

**Thí nghiệm.**

- Dữ liệu: LoCoMo-10 (1.540 câu), LongMemEval-s, MemoryArena.
- So sánh chính: GAAMA gốc với GAAMA-Q, cùng LLM, cùng mô hình nhúng, cùng giám khảo. Kèm RAG, Mem0, A-Mem, HippoRAG 2 (có sẵn kịch bản trong mã GAAMA), MemORAI nếu chạy lại được.
- Hai cấu hình LLM: GPT-4o-mini như bài gốc, và một mô hình mở như Qwen3-8B chạy trên Colab, để trả lời luôn điểm yếu chỉ một họ LLM.
- Ablation: bỏ từng thành phần; trọng số cố định so với trọng số học được; kết quả theo từng loại câu hỏi (một bước, nhiều bước, thời gian, mở, đối kháng).
- Chi phí: số token và độ trễ truy xuất. Bộ trọng số rất nhỏ nên gần như không tăng chi phí.

**Chi phí ước tính.** Phải chạy lại GAAMA gốc. Với GPT-4o-mini, mỗi lượt LoCoMo-10 có lẽ vài đến vài chục USD (mình chưa đo). Với Qwen3-8B trên Colab thì không tốn API, nhưng phải trỏ mã GAAMA sang một cổng tương thích OpenAI. Mã ghi hỗ trợ OpenAI và OpenRouter, chưa ghi vLLM; mình suy ra là đổi được địa chỉ API, cần thử.

**Rủi ro.**

- GAAMA là bản preprint, repo mới 7 sao. Reviewer có thể hỏi vì sao chọn gốc này; cách đỡ là so thêm với A-Mem (NeurIPS) và Mem0, hai gốc đã quen.
- Mảng bộ nhớ tác tử tăng nhanh, nên cần làm và nộp sớm.
- LoCoMo nhỏ, mức tăng 1-2 điểm có thể nằm trong nhiễu; cần chạy nhiều lần và báo khoảng tin cậy.
- Hợp ESWA (nhiều bài RAG và bộ nhớ trong danh sách mục 1.4) hơn EAAI.

### Đọc kỹ GAAMA và các bài mới: cải tiến nào còn đáng làm (cập nhật tối 17/12/2026)

**Sửa lại so với phần trên.** Bản mới nhất của GAAMA cho số khác bản mình đọc lúc đầu: GAAMA 79,1% chỉ hơn HippoRAG 2 0,9 điểm. Bản bỏ đồ thị, chỉ tìm theo độ tương đồng, được 77,8%, nên đồ thị chỉ góp 1,3 điểm (khoảng tin cậy 0,2 đến 2,3). Ý GAAMA-Q “học trọng số theo câu hỏi” đã có HAGE (2605.09942) làm bằng RL, nên không còn đủ mới để làm đóng góp chính.

**GAAMA đọc kỹ.**

- Xây bộ nhớ: mỗi lượt hội thoại là một episode, nối nhau bằng cạnh NEXT. Một lượt LLM rút fact (kèm độ tin) và concept chủ đề; lượt thứ hai tổng hợp reflection. Không có nút thực thể hay người.
- Truy xuất: lấy 40 nút gần nhất làm hạt giống, mở rộng 2 bước, chạy PPR (α = 0,6), chấm điểm theo công thức trên, rồi đóng gói tối đa 60 fact, 20 reflection, 80 episode trong 1.000 từ. Không gọi LLM.
- Theo loại câu hỏi: nhiều bước 72,4; thời gian 74,3; miền mở 47,0; một bước 86,8. Miền mở là chỗ yếu nhất của mọi hệ.
- Cách chấm: GPT-4o-mini chấm điểm theo tỉ lệ ý chính của đáp án có trong câu trả lời. Điểm này không so được với điểm J của bài khác, nên phải chạy lại mọi hệ theo cùng cách chấm.
- Tác giả có dùng bootstrap ghép cặp và kiểm định t theo 10 hội thoại. Bài của bạn nên làm y như vậy, vì mức chênh chỉ 1-2 điểm.

**Các bài mới đã làm từng ý cải tiến.**

| Ý cải tiến | Bài đã làm | Họ làm thế nào | Chỗ còn hở khi áp vào GAAMA |
| --- | --- | --- | --- |
| Học trọng số theo câu hỏi | HAGE (2605.09942); MemORAI (ACL Findings 2026) | HAGE học đặc trưng cạnh và bộ định tuyến bằng RL, cần LLM phân loại ý định; LoCoMo J 0,739 với GPT-4o-mini. MemORAI tính bằng công thức | Chưa ai làm trên đồ thị concept của GAAMA, chưa ai làm bằng học có giám sát rẻ không cần LLM lúc truy vấn |
| Chọn fact hay nguyên episode cho từng bằng chứng | FlexA-Mem (2610.33274); TriMem (2605.19952) | FlexA-Mem đổi độ chi tiết theo ngân sách bằng luật cố định theo loại tác vụ. TriMem giữ đoạn hội thoại gốc nối với fact | Chưa chọn theo từng câu hỏi trên đồ thị có cạnh fact → episode sẵn |
| Gộp fact mâu thuẫn, lỗi thời | Zep (cửa sổ hiệu lực); MOSAIC (2607.16211); REALM (2609.16053); Supersede (2606.27472) | Zep đánh dấu fact cũ hết hiệu lực. MOSAIC dò mâu thuẫn lúc lưu nhưng sót 34%. REALM tăng giảm trọng số cạnh sau mỗi câu hỏi (+2 điểm). Supersede cho thấy bộ nhớ giới hạn làm tụt câu cập nhật kiến thức | GAAMA chưa có và chưa từng chạy LongMemEval |
| Kiểm chứng trước khi ghi ngược | Ít bài | GRAFT chỉ đúng 22/40 fact ghi thêm | Còn trống, nhưng điểm tăng nhỏ |
| Chạy với mô hình mở nhỏ | HAGE (Qwen2.5-3B); TriMem (Qwen3-8B) | Chạy lại với mô hình nhỏ | GAAMA chỉ dùng GPT-4o-mini |

**Các cải tiến khả thi và đóng góp của từng cái.**

1. **Chọn độ chi tiết bằng chứng theo câu hỏi** (fact gọn hay nguyên episode gốc, trong ngân sách 1.000 từ). Đóng góp: giải đúng hướng tác giả GAAMA nêu; nhắm nhiều bước và miền mở, hai loại yếu nhất. Độ mới: trung bình, vì FlexA-Mem và TriMem gần nhưng không chọn theo từng câu hỏi trên đồ thị. Colab: dễ, gần như không huấn luyện.
2. **Hiệu lực thời gian và gộp fact mâu thuẫn** (cạnh “thay thế” giữa fact, cửa sổ hiệu lực, cập nhật tăng dần). Đóng góp: GAAMA lần đầu chạy được LongMemEval phần cập nhật kiến thức và thời gian; trả lời đúng hướng tác giả nêu. Độ mới: trung bình, vì ý đã có ở Zep, MOSAIC; điểm mới là áp vào đồ thị concept và đo trên cả hai bộ. Colab: cần thêm lượt LLM lúc ghi, tốn API.
3. **Học trọng số truy xuất có giám sát, không dùng RL.** Đóng góp: thay 7 tham số chỉnh tay; cho đồ thị đóng góp nhiều hơn 1,3 điểm. Độ mới: thấp, phải so trực tiếp với HAGE. Colab: rất dễ. Nên dùng làm thành phần phụ, không làm điểm chính.
4. **Kiểm chứng trước khi GRAFT ghi ngược.** Đóng góp: giảm fact sai bị ghi vào bộ nhớ, đo độ chính xác ghi ngược và độ bẩn bộ nhớ theo thời gian. Độ mới: khá, nhưng điểm tổng tăng nhỏ, khó thuyết phục reviewer.
5. **Chạy GAAMA với Qwen3-8B hoặc 4B trên Colab.** Đóng góp: chi phí thấp, triển khai nội bộ. Độ mới thấp; nên làm trục thí nghiệm cho mọi cải tiến chứ không tách thành bài.

**Mình đề xuất:** ghép 1 và 2 làm hai đóng góp chính, 5 làm trục thí nghiệm, 3 làm thành phần phụ nếu còn thời gian. So GAAMA gốc với bản cải tiến trên LoCoMo-10, LongMemEval-s và MemoryArena, cùng LLM, cùng cách chấm, có bootstrap ghép cặp. Rủi ro: mức tăng trên LoCoMo có thể chỉ 1-2 điểm; phần LongMemEval cập nhật kiến thức là chỗ dễ thấy chênh lệch nhất.

### Hướng B: Quy trách nhiệm lỗi rồi tự sửa trong hệ đa tác tử (đã có người làm, không nên chọn)

- Ý tưởng: khi hệ đa tác tử thất bại, xác định tác tử và bước gây lỗi, rồi chỉ chạy lại từ bước đó với cách sửa phù hợp loại lỗi, thay vì chạy lại cả chuỗi.
- Cải tiến so với: IBC (133044) dừng ở việc chỉ ra lỗi; FTDI (134164) sửa nhưng không định vị theo ý định tác tử.
- Dữ liệu: Who&When, GAIA, AssistantBench, có thể tự tiêm lỗi như FTDI.
- Độ khả thi: trung bình đến cao. Cần dựng lại vài hệ đa tác tử chuẩn (AG2 hoặc tương tự) để chạy thí nghiệm.

### Hướng C: Tranh luận đa tác tử có cổng độ tự tin và phát hiện đồng thuận giả

- Ý tưởng: chỉ mở tranh luận khi độ tự tin của câu trả lời đầu thấp; trong tranh luận, đo xem tác tử thật sự đổi lập luận hay chỉ đồng ý ngoài lời.
- Cải tiến so với: Socratic MAD (132208), GKMAD (130103), MAME (113126) chạy tranh luận cho mọi câu; ADMA (129273) tự nhận tốn chi phí; bài đàm phán (132250) mới nêu đồng thuận giả nhưng chưa đo trong tranh luận.
- Dữ liệu: FOLK hoặc HoVER cho kiểm chứng; GSM8K, StrategyQA cho lập luận.
- Độ khả thi: cao, nhưng mảng tranh luận đang đông người làm, nên cần kết quả số rõ ràng mới nổi bật.

### Hướng D: Tác tử LLM cho vận hành và phân tích dữ liệu UAV có cổng an toàn tất định (mình đề xuất nhất, gộp với A’)

- Ý tưởng: trợ lý đa tác tử đọc log bay, ảnh, kế hoạch nhiệm vụ để kiểm tra tuân thủ, tóm tắt sự cố, đề xuất kế hoạch; mọi hành động có rủi ro đi qua lớp kiểm tra tất định.
- Cải tiến so với: UFA (132859) chỉ điều tra vi phạm sau khi bay, dùng hơn 200 log; SEL (133781) và bài cổng công cụ (134910) cho thấy cổng tất định hiệu quả nhưng chưa áp vào UAV.
- Dữ liệu và tài nguyên: log bay và dữ liệu nhiệm vụ của CT UAV (cần công ty cho phép dùng và công bố), quy định bay Việt Nam, mô hình mở tinh chỉnh LoRA.
- Độ khả thi: trung bình. Điểm mạnh là dữ liệu và bối cảnh thật mà ít nhóm có; điểm vướng là quyền dùng dữ liệu công ty và công sức gán nhãn. Hợp EAAI vì thiên về ứng dụng kỹ thuật.

### Hướng E: Tác tử RAG cho tiếng Việt, kể cả văn bản không dấu

- Ý tưởng: bộ benchmark và khung tác tử hỏi đáp có công cụ cho tiếng Việt, đo độ bền khi câu hỏi viết không dấu hoặc lẫn tiếng Anh.
- Cải tiến so với: ViANLI (130109) mới dừng ở NLI cấp câu; bài đánh giá sản phẩm đa ngôn ngữ (134388) chỉ dịch sang một ngôn ngữ rồi xử lý. Có thể nối với hướng bài LLM đọc tiếng Việt không dấu bạn đang làm.
- Dữ liệu: phải tự xây; có thể dùng văn bản pháp luật, tin tức, kết hợp chuyển không dấu tự động.
- Độ khả thi: trung bình. Tính mới cao vì hai tạp chí chưa có bài tác tử tiếng Việt, nhưng tốn công xây dữ liệu và cần lý do vì sao tiếng Việt khó, để không bị xem là bài “chỉ đổi ngôn ngữ”.

## 4. Bước tiếp theo nên làm

1. Chọn một hướng, rồi tải toàn văn 4-5 bài gần nhất với hướng đó qua thư viện trường (bài 134910, 132156, 134388, 133347, 131476, 116616 truy cập mở, đọc được ngay).
2. Đọc kỹ phần thí nghiệm của các bài đó để lấy baseline, chỉ số và cấu hình phần cứng.
3. Kiểm tra lời mời nộp bài số chuyên đề Agentic AI của EAAI (hạn nộp, phạm vi).
