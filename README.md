# qaoacone-lab

Mô phỏng đồ chơi của bài báo **"Early measurement and truncation of QAOA
light cones: exact rules and worst-case error bounds"** (Quốc Chương
Nguyễn, arXiv:2612.26572, nộp 16/12/2026):
https://arxiv.org/abs/2612.26572

## Bài toán

Trong QAOA cho Max-Cut ở độ sâu `p`, xác suất một cạnh `(u,v)` bị cắt
chỉ phụ thuộc vào *light cone* của nó — các nút trong khoảng cách `p`.
Bài báo hỏi hai câu: nút nào biến thành bit cổ điển được mà không sai
số, và nếu biến quá sớm thì sai số lớn tới đâu trong trường hợp xấu
nhất?

- **Quy tắc chính xác (Theorem 3):** nút ở khoảng cách `r` đo được ngay
  sau mixer layer `p-r`; lớp ngoài cùng (khoảng cách `p`) là bit ngẫu
  nhiên công bằng từ đầu. Ở `p=2`, lịch đo tuần tự chỉ cần tối đa
  `3 + pw(G[N_1])` qubit cho một cạnh — phụ thuộc cách các hàng xóm của
  cạnh nối với nhau (pathwidth), không phụ thuộc bậc của chúng.
- **Hai quy tắc cắt cụt** cho nút ở khoảng cách `p-1` bị cổ điển hoá
  quá sớm: *Markov* (đo giữa cost layer 1 và mixer 1; bit lật với xác
  suất `sin²β₁` trước layer 2 — một dạng cắt cụt Pauli-path) và *xóa
  liên kết* (bit ngẫu nhiên ở layer 1, liên kết bị xóa từ layer 2).
  Cận sai số worst-case có hằng số tường minh (công thức (5), (6));
  mỗi hàng xóm riêng (private) ở lớp vỏ nhân sai số Markov với
  `|cos γ₁|` vì nó "ghi lại" bit của nút và phá giao thoa mà quy tắc
  bỏ qua. Ví dụ 3–4 nút đạt cả hai cận ở `p=2` (Proposition 13).
  Theorems 14–15 mở rộng cho nút ở mọi khoảng cách và đồ thị có trọng
  số. Bài báo tự kết luận: cận thường lỏng, hiếm khi chứng nhận được
  cắt cụt hữu ích, và không nên dùng để chọn giữa hai quy tắc.

Repo này cài statevector chính xác (đo giữa mạch mô phỏng bằng rẽ
nhánh theo kết quả đo, nên kênh khử pha là chính xác), cả hai quy tắc,
mọi cận (5)(6), Corollary 11, Theorems 14–15, cận lỗi đọc (3), và lịch
register tuần tự ở `p=2` với thứ tự tối ưu bằng DP trên tập con
(pathwidth = vertex separation). Quy ước dấu đúng nguyên văn bài báo:
`D_k = exp(iγ_k·cut)`, `M_k = exp(-iβ_k X)`.

## Chạy

```bash
python3 -m unittest discover -s tests -v            # 20 test
PYTHONPATH=. python3 benchmarks/bench_qaoacone.py   # 15 bảng, ~164 giây
```

Không bắt buộc thư viện ngoài: nếu có `numpy` thì dùng đường nhanh
(statevector vector hoá, kết quả khớp bản thuần Python tới 1e-16),
không có thì tự chạy bản thuần.

## Phát hiện chính (đo được)

- **Tái lập tuyệt đối các mốc của bài báo.** Lịch Theorem 3 sai số
  ≤3,3e-16 ở `p=1..4` trong khi đo sớm ngây thơ (trước layer 1) sai
  trung vị 0,006/0,019/0,043 ở `p=2/3/4`, max 0,23. Proposition 13:
  tam giác đạt cận Markov đúng từng chữ số (sai số = cận =
  `(√5-1)/4 ≈ 0,3090`, `f=(3-√5)/4`, `f^M=1/2`), gắn thêm `ℓ` lá riêng
  sai số nhân đúng `|cos γ₁|^ℓ` với tỉ lệ sai số/cận = 1,0000 cho mọi
  `ℓ=0..5`; 4-cycle đạt cận xóa `√3/2 ≈ 0,8660` tại `γ₂=2π/3`, và tỉ
  lệ sai số Markov/cận Corollary 11 tiến về 1 khi góc nhỏ
  (0,64 → 0,999 khi `s` 0,4 → 0,02). Ví dụ mục 7: `ε_w = 0,696` khớp.
  Bảng 4 cây 3-regular ở góc tối ưu tự tìm bằng Nelder–Mead
  (`γ≈(0,488; 0,898)`, `β≈(-0,555; -0,292)`): `f=0,7559`, cắt cả 4
  hàng xóm Markov sai 0,1082/cận 0,283, xóa sai 0,0143/cận 0,958 —
  trùng số bài báo (0,7559; 0,1082/0,28; 0,0143/0,96).
- **Cơ chế hàng xóm riêng là đẳng thức, không phải bất đẳng thức.**
  Trên đồ thị ngẫu nhiên, mỗi lá riêng nhân sai số Markov đúng hệ số
  `|cos γ₁|` tới 3 chữ số thập phân ở mọi `γ₁` thử (0,921/0,697/0,362
  mỗi lá). Lá *chung* (nối cả một nút `L₁` khác, không còn "private")
  vẫn giúp nhưng yếu dần: sau 4 lá sai số 0,0099 so 0,0091 của lá
  riêng — cơ chế ghi-bit chỉ cần hàng xóm không nối ngược vào light
  cone bằng đường khác.
- **Cận không xếp hạng được hai quy tắc — và thứ hạng đảo theo góc.**
  Ở góc cây tối ưu trên 3-regular, xóa thắng Markov 90% trường hợp
  (sai số TB 0,021 so 0,065) dù cận Markov nhỏ hơn cận xóa ~8 lần
  (trung vị cận/sai số 3,7 so 30,4); ở góc ngẫu nhiên Markov thắng
  82%. Trên BA: xóa thắng 36% (góc cây) và 22% (góc ngẫu nhiên). Đúng
  cảnh báo của bài báo, đo được định lượng: chọn quy tắc theo cận sẽ
  chọn sai ở đúng chế độ góc người ta thật sự dùng.
- **Bậc sai số góc nhỏ khớp lý thuyết:** co mọi góc cùng lúc, độ dốc
  log-log trung vị Markov 5,85 (`c_w=1`, bài báo 6) và 3,57 (`c_w=2`,
  bài báo 4), xóa 3,68/3,44 (bài báo 4). Cận Markov bậc 3 nhưng sai số
  thật bậc 6 — cận lỏng thêm ~3 bậc ở góc nhỏ.
- **Register `p=2` nhỏ thật trên đồ thị thưa, sụp đúng ở clique.**
  3-regular n=300: `|L₁|=6` nhưng lịch tuần tự TB 3,0 max 3 qubit.
  BA n=1000 (mẫu 250 cạnh): `|L₁|` TB 20,6 max 97, lịch TB 3,4 max 5.
  Lưới 30×30: max 4. Cụm clique chồng lấp: `|L₁|` TB 21,6, lịch TB
  13,3 max 17 — pathwidth của vùng hàng xóm quyết định tất cả. Vùng
  hàng xóm là clique `m` nút nối cả hai đầu cạnh thì lịch cần đúng
  `m+2` (không tiết kiệm gì ngoài lớp vỏ), trong khi cây bậc 8 với
  cùng `|L₁|=16` chỉ cần 3 qubit.
- **Cận theo bậc `D`:** tổng cận Markov bị chặn (~0,45 tại `D=1000`
  với góc co `γ∝1/√D`) nhờ thừa số hàng xóm riêng, trong khi cận
  norm-only phình 0,77 → 24,3 và cận xóa 0,96 → 27,1 — tái lập phân
  tích tiệm cận của bài báo. Nhưng cận Markov bị chặn ở hằng số chứ
  không về 0, trong khi sai số thật giảm.
- **`p=3` và trọng số: cận càng lỏng.** Nút khoảng cách 1: sai số
  Markov trung vị 0,072, cận trung vị 0,696 (gần trần 1/2 của một lần
  đo); khoảng cách 2: 0,0115 so cận 0,219. Đồ thị có trọng số không
  vi phạm cận lần nào nhưng cận/sai số trung vị 50–309 lần, lỏng nhất
  khi trọng số nhỏ (cận gần như không cảm nhận được `J` nhỏ qua
  `dist(Jγ, πZ)` cộng dồn).
- **Cận hiếm khi chứng nhận được việc hữu ích — trừ góc ngẫu nhiên.**
  Ở góc cây tối ưu trên BA n=14, chỉ 1,6% nút có cận Markov <0,1 và
  0% có cận <0,01, trong khi 60,6% nút thật sự có sai số <0,01. Ở góc
  ngẫu nhiên (thường nhỏ hơn) 69,9% cận <0,1. Chứng nhận được hay
  không chủ yếu do độ lớn góc, không do đồ thị.
- **Chọn nút an toàn nhất: cận thua cả "norm-only".** Cặp nút có cận
  lớn hơn thì sai số lớn hơn chỉ 63% (bài báo 69%, đoán bừa 50%).
  Chọn nút an toàn nhất bằng cận đúng 22% (đoán bừa 19%), Kendall τ
  0,27; norm-only (bỏ thừa số hàng xóm riêng) đúng 30%, τ 0,57. Thừa
  số private làm tổng cận nhỏ đi nhiều nhưng *làm hại* việc xếp hạng
  từng nút trên đồ thị nhỏ. "Bậc cao thì an toàn" sai hướng: τ −0,09,
  nút chọn theo bậc cao có sai số TB gần gấp đôi nút chọn theo cận.
- **Cắt nhiều nút: sai số bão hoà, cận cộng tuyến tính.** Trên BA
  (m=3) ở góc cây, cắt `k=1..6` hàng xóm: sai số TB đứng yên
  0,006–0,016 trong khi tổng cận tăng 0,21 → 1,27 (tỉ lệ trung vị tới
  222 lần). Đây là câu hỏi mở đầu tiên của bài báo (cận cho nhiều nút
  có nắm được sự triệt tiêu không) — ở quy mô này triệt tiêu là hiệu
  ứng chính, không phải nhiễu.
- **Lỗi đọc kết quả đo:** `|f_q − f|` đo được nhỏ hơn cận
  `q·Σκ_w` khoảng 21 lần ở mọi `q` (0,0007 so 0,019 tại `q=1%`):
  giá thật của register nhỏ rẻ hơn cận eq. (3) nhiều, nhưng vẫn tăng
  tuyến tính theo `q` và theo số hàng xóm.

## Giới hạn

- Statevector chính xác nên đồ thị mô phỏng ≤14 nút (trừ register và
  cận giải tích, chạy trên đồ thị tới 1000 nút). Cây `D>3` ở Bảng 10
  là cận giải tích theo công thức bài báo, không phải sai số đo.
- Lịch register `p=3` chưa cài (bài báo dùng greedy; ở đây chỉ đo
  `p=2` với thứ tự tối ưu DP/greedy và pathwidth chính xác ≤14 nút).
- Góc "cây tối ưu" là góc tối ưu của cây 3-regular dùng cho mọi họ đồ
  thị, không phải góc khớp bậc từng đồ thị như bài báo.
- Không kiểm chứng Lean; đây là mô phỏng số đối chiếu các định lý.

## English summary

Toy exact state-vector simulation of Nguyen's QAOA light-cone paper
(arXiv:2612.26572): the exact early-measurement schedule (Theorem 3),
the Markov and deletion truncation rules with their worst-case bounds
(Theorems 8/14/15, Corollary 11), readout-error bound, and the `p=2`
sequential register schedule with DP-optimal ordering (pathwidth).
Headline checks reproduce the paper exactly: Proposition 13 attained
bounds (0.3090 Markov on the triangle, `|cos γ₁|^ℓ` per private leaf,
0.8660 deletion on the 4-cycle), Table 4 on the 3-regular tree
(`f=0.7559`, Markov 0.1082/0.283 vs deletion 0.0143/0.958), and the
Section 7 worked example `ε_w=0.696`. Measured findings: the private-
neighbour factor is an exact identity for the error, not just the
bound; the bounds mis-rank the two rules at tree-optimal angles
(deletion wins 90% on 3-regular graphs while its bound is ~8x larger);
small-angle error powers match (6/4/4); registers stay at 3–6 qubits
on sparse graphs including hubs but collapse to `m+2` on clique
neighbourhoods; multi-node truncation error saturates while the summed
bound grows linearly; and the bound is a worse safest-node predictor
than the norm-only variant. 20 unit tests, 15 benchmark tables, numpy
optional.
