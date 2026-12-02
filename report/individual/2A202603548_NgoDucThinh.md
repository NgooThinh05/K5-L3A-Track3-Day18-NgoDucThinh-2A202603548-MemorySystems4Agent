# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Ngô Đức Thịnh
- **MSSV:** `2A202603548`
- **Link repo:** https://github.com/NgooThinh05/K5-L3A-Track3-Day18-NgoDucThinh-2A202603548-MemorySystems4Agent
- **Base commit trước khi hoàn thiện bài:** `fab9df1` (cập nhật commit mới nhất khi push lên repo cá nhân)
- **Môi trường thực tế:** Python `3.11.9`, Windows 11 (PowerShell), chạy hoàn toàn ở chế độ offline (`force_offline=True`).
- **Lệnh cài đặt và chạy kiểm chứng từ root repo:**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  python -m pip install -r lab/config/requirements.txt
  python lab/tools/check_frozen.py
  python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
  python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
  python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
  python lab/tools/test_lab.py -q
  ```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ và phân tách Agent
- **Lớp 1 — Within-session memory (`BaselineAgent` trong `lab/src/agent_baseline.py`):**
  - Lưu lịch sử hội thoại theo từng `thread_id` trong `self.sessions` (`SessionState(messages, token_usage, prompt_tokens_processed)`).
  - Không tạo hoặc đọc file `User.md` (`memory_file_size` luôn là `0`), không nén lịch sử (`compaction_count` luôn là `0`). Khi sang `thread_id` mới, agent quên hoàn toàn thông tin ở các thread trước.
- **Lớp 2 — Persistent user profile (`UserProfileStore` trong `lab/src/memory_store.py`):**
  - Ánh xạ mỗi `user_id` tới `state/profiles/<user_id>/User.md`.
  - Hàm `path_for(user_id)` kiểm tra chuỗi rỗng, `.`/`..`, ký tự phân tách đường dẫn (`/`, `\`, `:`, `\x00`, `..`) và xác minh bằng `Path.resolve().is_relative_to(root_resolved)`, ném `ValueError` nếu có dấu hiệu path traversal.
  - Định dạng lưu trữ có cấu trúc Markdown dễ đọc/sửa: mỗi fact được lưu một dòng `- **key**: value`, hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện), `file_size`, `facts`, và `upsert_facts` (gộp thêm giá trị mới cho `interests` và ghi đè giá trị mới cho các trường đơn trị).
- **Lớp 3 — Compact memory (`CompactMemoryManager` & `summarize_messages` trong `lab/src/memory_store.py`):**
  - Lưu trạng thái riêng cho từng thread (`messages`, `summary`, `compactions`).
  - Trong `AdvancedAgent` (`lab/src/agent_advanced.py`), mỗi thread được định danh nội bộ qua `_scoped_thread_id(user_id, thread_id) -> f"{user_id}::{thread_id}"` để hai user khác nhau dù dùng chung `thread_id` vẫn cô lập hoàn toàn `messages`, `summary` và `compactions`.
  - Khi tổng `estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)` vượt `threshold_tokens` và số lượng tin nhắn lớn hơn `keep_messages`, `CompactMemoryManager.append` tách các tin nhắn cũ hơn phần `keep_messages` gần nhất, nén thành bullet qua `summarize_messages`, gộp có kế thừa với `summary` trước đó qua `_merge_summary` (giữ các dòng đầu chứa thông tin định danh và các dòng gần nhất), rồi tăng `compactions`.

### 2. Estimator, xử lý correction/nhiễu và luồng phản hồi AdvancedAgent
- **Token estimator (`estimate_tokens`):** loại bỏ khoảng trắng đầu/cuối; trả về `0` nếu rỗng, ngược lại trả về `max(1, (len(cleaned) + 3) // 4)`. Cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager` dùng chung một estimator này.
- **Trích xuất fact (`extract_profile_updates`):**
  - Dùng `vi_text.split_sentences` và `vi_text.find_known_locations` để tách câu và nhận diện địa danh chuẩn NFC.
  - Bỏ qua các câu hỏi (`?` hoặc chứa từ khóa hỏi như `phải không`, `ở đâu`, `tên gì`, `là gì`, `nhắc lại`, `đâu mới là`, ...).
  - Loại bỏ nhiễu và phủ định: `_extract_location` bỏ qua địa danh đi kèm cụm `"không còn ở"`, `"không sống ở"`, `"từ <old> sang"`, `"chỉ là nơi đi họp"`, `"ví dụ cũ"`, `"đừng lấy"`; `_extract_profession` tách mệnh đề và bỏ qua mệnh đề chứa `"chỉ là câu đùa"`, `"không còn làm"`, `"đừng nói"`, `"thông tin cũ"`.
  - Khi có đính chính (ví dụ chuyển từ Đà Nẵng sang Huế, hoặc từ backend engineer sang MLOps engineer), dict cập nhật trả về giá trị mới nhất và `upsert_facts` ghi đè vào `User.md`, không giữ song song giá trị cũ gây nhiễu recall.
- **Luồng xử lý một lượt (`AdvancedAgent._reply_offline`):**
  1. Trích xuất fact ổn định (`extract_profile_updates`).
  2. Cập nhật `User.md` (`profile_store.upsert_facts`).
  3. Ghi message user vào `compact_memory.append`.
  4. Đo `prompt_tokens` bằng `_estimate_prompt_context_tokens`: tổng token của `User.md` + `summary` + các tin nhắn `recent` đang giữ.
  5. Sinh phản hồi tất định (`_offline_response`) đọc trực tiếp từ đĩa qua `profile_store.facts(user_id)` và chỉ chọn các trường khớp từ khóa câu hỏi (không lặp lại từ khóa cũ/nhiễu từ câu hỏi của người dùng).
  6. Ghi message assistant vào `compact_memory.append`, cộng dồn `thread_prompt_tokens` và `thread_tokens` (`estimate_tokens(message) + estimate_tokens(response_text)`).

---

## Hai bảng benchmark CP4

Kết quả chạy thật được lưu tại `lab/results/benchmark.txt`:

### Bảng 1: Standard Benchmark (`lab/raw-data/conversations.json` — 10 conversations, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3200 | 14164 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 3157 | 22153 | 1.000 | 5.00 | 399 | 0 |

### Bảng 2: Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json` — 1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2928 | 23647 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2834 | 8408 | 1.000 | 5.00 | 265 | 12 |

### Định nghĩa phép đo và giao thức chạy lại
- **Chuẩn hóa Cross-session recall (`recall_points`):** chuẩn hóa Unicode `NFC` và `.casefold()` cho cả `answer` và từng chuỗi trong `expected_contains`. Nếu `expected` rỗng trả `0.0`; khớp toàn bộ trả `1.0`; khớp một phần trả `0.5`; không khớp trả `0.0`.
- **Công thức heuristic Response quality (`heuristic_quality` trong `[0, 5]`):**
  - Nếu câu trả lời sau khi `.strip()` rỗng: trả `0.0`.
  - Ngược lại:
    $$\text{quality} = \min\Big(5.0,\ \max\big(0.0,\ 3.5 \times \text{recall} + 0.5 + 0.5 \cdot \mathbb{I}[10 \le \text{len}(\text{answer}) \le 300] + 0.5 \cdot \mathbb{I}[\text{recall} = 1.0 \lor (\text{":"} \in \text{answer}) \lor (\text{"- "} \in \text{answer})]\big)\Big)$$
  - *Lưu ý:* đây là heuristic hình thức dựa trên độ phủ chuỗi kỳ vọng, độ gọn và cấu trúc gạch đầu dòng, **không phải** đánh giá ngữ nghĩa của LLM thật.
- **Phạm vi cộng dồn chỉ số:** mỗi conversation được nạp vào một thread train riêng; ngay sau đó từng câu hỏi recall được hỏi trên một thread mới riêng biệt. `Agent tokens only`, `Prompt tokens processed` và `Compactions` cộng trên toàn bộ cả thread train và các thread recall.
- **State sạch và tính lặp lại:** hàm `main()` trong `lab/src/benchmark.py` tạo `tempfile.TemporaryDirectory()` riêng cho từng suite (`Standard` và `Stress`). Khi chạy `python lab/src/benchmark.py` hai lần liên tiếp, kết quả ở cả 2 lần giống hệt nhau trên toàn bộ 6 chỉ số.

---

## Phân tích và test CP5

### 1. Phân tích hành vi và đánh đổi (Trade-offs)
- **Recall qua instance mới & cô lập:** `BaselineAgent` chỉ lưu lịch sử trong RAM theo `thread_id`, nên đạt `0.000` recall ở mọi thread mới. `AdvancedAgent` đọc/ghi hồ sơ từ đĩa (`User.md`), giúp nhớ chính xác ngay cả khi khởi tạo một instance `AdvancedAgent` hoàn toàn mới và đạt **`1.000`** recall (`5.00` quality) trên cả hai bộ Standard và Long-Context Stress.
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn/vừa (Standard: 22,153 vs 14,164):** Mỗi conversation trong Standard chỉ có ~10 lượt ngắn nên tổng ngữ cảnh mỗi thread chưa vượt ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`). Trong khi đó, mỗi lượt của `AdvancedAgent` phải cộng thêm phần `User.md` đã tích lũy (`399 bytes`) vào prompt, khiến `Prompt tokens processed` cao hơn Baseline ~56% dù `Agent tokens only` gần tương đương (`3157` vs `3200`).
- **Hiệu quả của Compact memory ở chuỗi dài (Stress: 8,408 vs 23,647):** Khi hội thoại dài với nhiều lượt chứa đoạn tin tức dài (`advanced_long_context.json`), `BaselineAgent` phải nạp lại toàn bộ lịch sử phình to qua từng lượt (`23,647` prompt tokens). `AdvancedAgent` kích hoạt nén **12 lần**, chỉ giữ `4` tin nhắn gần nhất + phần `summary` ngắn gọn + `User.md`, giúp giảm `Prompt tokens processed` từ `23,647` xuống còn `8,408` (**giảm ~64.4%**) trong khi vẫn giữ recall `1.000`.
- **Memory growth và rủi ro của hệ thống nhớ:**
  - Kích thước `User.md` tăng lên `399 bytes` (Standard) và `265 bytes` (Stress) so với `0 bytes` của Baseline. Nếu không có cơ chế kiểm soát/đính chính hoặc memory decay theo thời gian, file hồ sơ có thể phình to và tăng chi phí prompt cố định ở mọi phiên sau.
  - Nếu extractor nhận diện nhầm nhiễu hoặc ghi nhận câu nói thiếu chắc chắn (`"đang cân nhắc..."`), fact sai/chưa chốt sẽ nằm dai dẳng trong `User.md`.
  - Khi nén lặp nhiều lần (`_merge_summary`), các chi tiết phụ ở phần giữa lịch sử có thể bị lược bỏ, đánh đổi độ chi tiết để đổi lấy giới hạn token.
  - Giới hạn của mô phỏng offline: trích xuất fact dựa trên rule/từ khóa nên chưa linh hoạt với cách diễn đạt ẩn dụ mới; so khớp chuỗi (`expected_contains`) có thể bỏ sót các câu diễn đạt đúng về mặt ngữ nghĩa nhưng khác từ vựng.

### 2. Kiểm chứng qua test cá nhân và lỗi đã sửa
- **Bốn test cốt lõi + test mở rộng/bonus trong `lab/tests/student/test_agents.py`:**
  1. `test_user_markdown_read_write_edit`: kiểm tra đọc user mới, ghi/sửa đúng 1 lần xuất hiện trong `User.md`, đếm byte thực tế, cô lập user và chặn path traversal (`ValueError`).
  2. `test_compact_trigger`: kiểm tra thread dài kích hoạt compaction (`compaction_count > 0`), tạo `summary` khác rỗng và giữ đúng số lượng message gần nhất.
  3. `test_cross_session_recall`: đối chứng trực tiếp `BaselineAgent` (quên ở thread mới, `memory_file_size == 0`) và `AdvancedAgent` sau khi khởi tạo lại instance mới (nhớ đúng tên và nơi ở).
  4. `test_compact_reduces_prompt_load_on_long_thread`: kiểm chứng trên 24 lượt dài rằng `AdvancedAgent` có `compactions > 0` và `prompt_token_usage` nhỏ hơn hẳn `BaselineAgent`.
  5. `test_correction_and_noise_outside_dataset` (ngoài dataset): kiểm tra user mới (`minhthu`) đính chính cả nơi ở (`Cần Thơ -> Đà Lạt`) lẫn nghề nghiệp (`data scientist -> AI engineer`), kèm nhiễu (`Tokyo` đi họp, `Product manager` câu đùa) và câu hỏi kiểm tra; xác nhận sau restart chỉ còn fact mới đúng.
  6. `test_bonus_confidence_threshold_blocks_low_confidence` (Bonus B1): đối chứng `confidence_threshold=0.0` vs `0.7` trên câu nói do dự (`"đang cân nhắc chuyển sang sống ở Singapore"`).
  7. `test_bonus_memory_decay_prunes_stale_low_frequency_facts` (Bonus B2): kiểm chứng `apply_memory_decay` loại bỏ fact cũ ít nhắc lại (`favorite_food`, `favorite_drink`) nhưng giữ lại `name` (protected) và `location` (được nhắc lại 2 lần).
- **Log kiểm chứng thật:**
  - `lab/results/pytest-core.txt`: `27 passed in 0.56s`.
  - `lab/results/pytest-student.txt`: `7 passed in 0.31s`.
  - Kiểm tra tổng hợp `python lab/tools/test_lab.py -q`: `54 passed in 1.67s` (gồm smoke + autograder + student) và `check_frozen.py` báo `FROZEN OK: 39/39 protected files match.`
- **Lỗi thực tế đã gặp và cách khắc phục:**
  - *Lỗi 1 (CP3):* Khi chạy `test_advanced_recalls_after_instance_restart` với câu hỏi `"Tên mình và nơi mình đang sống là gì?"`, `AdvancedAgent._offline_response` chỉ trả về `- Tên: Lan Anh` và bỏ sót `Nha Trang` vì `_FIELD_QUERY_KEYWORDS["location"]` thiếu cụm khớp `"nơi mình đang sống"`. Sau khi bổ sung `"đang sống"`, `"nơi mình"`, `"sống"` (và sau đó bổ sung `"còn ở"` cho `conv-06`), toàn bộ câu recall vị trí đều chính xác.
  - *Lỗi 2 (CP4 — `conv-10` thiếu `"ngắn gọn"`):* Lượt ở `conv-09` (`"cách trình bày có ví dụ thực chiến"`) ghi đè `response_style` cũ (`"ngắn gọn, có bullet, có ví dụ thực tế"`), khiến Standard recall ban đầu chỉ đạt `0.929`. Sau khi cập nhật `UserProfileStore.upsert_facts` để gộp mục không trùng cho `response_style` (tương tự `interests`), Standard recall tăng lên **`1.000`** (`5.00` quality).
  - *Lỗi 3 (CP5 trên Windows):* Trong `test_user_markdown_read_write_edit`, `file_size()` trả về `60` bytes trong khi `read_text().encode("utf-8")` là `57` bytes do Windows `Path.write_text` chuyển `\n` sang `\r\n` trên đĩa. Đã sửa assertion sang so sánh với `len(store.path_for("user_a").read_bytes())`.

---

## Bonus và tự đánh giá

### 1. B1 — Confidence threshold có tác dụng (+3/3 điểm)
- **Thiết kế:** `extract_profile_updates_with_confidence` và `_sentence_confidence` trong `lab/src/memory_store.py` gán độ tin cậy `0.45` cho các câu có từ khóa do dự (`"đang cân nhắc"`, `"tính chuyển"`, `"hình như"`, `"có lẽ"`, `"chưa chắc"`, `"dự định"`, `"có thể sẽ"`, `"có thể là"`, ...), `0.95` cho câu khẳng định/đính chính mạnh và `0.85` cho câu khẳng định thông thường. `AdvancedAgent._reply_offline` lọc fact theo `self.config.confidence_threshold` (mặc định `0.7` trong `LabConfig`).
- **Đối chứng trước/sau (`test_bonus_confidence_threshold_blocks_low_confidence`):**
  - *Trước (`confidence_threshold=0.0`):* câu `"Mình đang cân nhắc chuyển sang sống ở Singapore."` ghi đè `location` từ `Huế` thành `Singapore`, khiến agent trả lời sai nơi ở hiện tại là `Singapore`.
  - *Sau (`confidence_threshold=0.7`):* fact có confidence `0.45 < 0.7` bị chặn không ghi vào `User.md`, nên hồ sơ và câu trả lời vẫn giữ đúng `Huế`.

### 2. B2 — Memory decay có kiểm soát (+3/3 điểm)
- **Thiết kế:** `UserProfileStore` lưu metadata `fact_meta[user_id][key] = {"last_seen_step": int, "mentions": int}` khi gọi `upsert_facts(..., step=self.turn_counter)`. Hàm `decay_facts` (gọi qua `AdvancedAgent.apply_memory_decay(user_id, max_age, min_mentions=2, protected_keys=("name",))`) xóa khỏi `User.md` các fact không thuộc `protected_keys` có tuổi logic `(current_step - last_seen_step) > max_age` và số lần nhắc `< min_mentions`.
- **Thực nghiệm xác định (`test_bonus_memory_decay_prunes_stale_low_frequency_facts`):**
  - Nạp 4 fact ở lượt 1 (`name=Lan Anh`, `location=Huế`, `favorite_food=mì Quảng`, `favorite_drink=cà phê sữa đá`), nhắc lại `location=Huế` ở lượt 2 (`mentions=2`), rồi thêm 7 lượt hội thoại trung tính (`turn_counter = 9`).
  - Gọi `apply_memory_decay("decay_user", max_age=4, min_mentions=2)`: `favorite_food` và `favorite_drink` (tuổi `8 > 4`, `mentions=1 < 2`) bị cắt tỉa, kích thước `User.md` giảm xuống, trong khi `name` (protected) và `location` (được củng cố 2 lần) vẫn được giữ nguyên và recall chính xác.
- **Tác động recall và rủi ro:** Memory decay giúp kiểm soát tăng trưởng file `User.md` và chi phí prompt trên các phiên dài, nhưng có rủi ro **quên nhầm fact dài hạn vẫn còn đúng** (như `favorite_drink` hay `pet`) nếu người dùng không nhắc lại thường xuyên trong ngưỡng `max_age`. Vì vậy trong thiết kế chỉ xóa có kiểm soát khi gọi `apply_memory_decay` và bảo vệ các trường cốt lõi (`protected_keys=("name",)`).

### 3. B3 — Live mode (0/4 điểm)
- **Không thực hiện:** Bài nộp chạy 100% offline theo phần bắt buộc để không yêu cầu API key hay kết nối mạng khi chấm.

### 4. Tự đánh giá tổng thể
- **Phần bắt buộc (`100/100`):**
  - **C1 (5/5), C2 (10/10), C3 (15/15):** Hoàn thiện `memory_store.py`, CRUD + path safety, compact memory kế thừa summary cũ, `cp1` 11/11 passed.
  - **C4 (10/10):** `BaselineAgent` nhớ trong thread, quên qua thread mới, không tạo `User.md`, đếm đủ 2 counter, `cp2` 2/2 passed.
  - **C5 (15/15), C6 (10/10):** `AdvancedAgent` nhớ qua restart, xử lý correction/nhiễu, `cp3` 6/6 passed và Standard recall `1.000`.
  - **C7 (10/10), C8 (10/10):** `benchmark.py` đủ 6 chỉ số, công thức quality `0–5`, giao thức fresh thread + state sạch lặp lại 100%, `cp4` 8/8 passed.
  - **C9 (5/5):** 4 test cá nhân + 1 test ngoài dataset + 2 test bonus trong `lab/tests/student/test_agents.py` (7/7 passed).
  - **C10 (10/10):** Báo cáo `2A202603548_NgoDucThinh.md` đầy đủ phân tích và log thật trong `lab/results/`.
- **Phần Bonus (`6/10`):** B1 (`+3/3`), B2 (`+3/3`), B3 (`0/4`).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Trợ lý AI (Antigravity / Gemini) hỗ trợ rà soát yêu cầu đề bài, cấu trúc hàm theo scaffold, viết các ca test bổ sung và kiểm tra tính nhất quán giữa code với `docs/contracts.md`. Mọi kết quả code, pytest và benchmark đều được chạy trực tiếp trong `.venv` trên máy cá nhân và đối chiếu với output thực tế.
- **Tài liệu tham khảo:** `README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `lab/src/README.md` và mã nguồn cho sẵn (`config.py`, `vi_text.py`).
- **Khó khăn và quyết định thiết kế:** Khó khăn lớn nhất là xử lý tiếng Việt có câu đính chính lồng nhiều vế (ví dụ `"Mình không còn ở Đà Nẵng, giờ chuyển sang sống ở Huế"` hay `"Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer"`). Quyết định thiết kế tách theo mệnh đề và lọc cụm phủ định/nhiễu trước khi lấy giá trị dương tính cuối cùng giúp giữ hồ sơ `User.md` sạch mà không cần phụ thuộc vào LLM khi chạy offline.
