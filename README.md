# doubleblind-lab

Mô phỏng chính xác (số hữu tỉ `Fraction`, thư viện chuẩn thuần) hiện tượng
**"double blindness"** của độ bất định ensemble: hai cách mà tín hiệu bất
đồng (disagreement) giữa các mô hình/fold trở nên mù trước sai số thật,
cùng phân rã ANOVA ba thành phần của tensor dự đoán và bài toán stacking
có phạt độ nhạy fold so với trung bình đều dưới dịch chuyển scaffold.

Lấy cảm hứng từ abstract arXiv:2612.34657, *Double Blindness and Parsimony
in Heterogeneous Molecular Ensembles under Scaffold Shift* (Li, Wang, Ye,
Dai, Liu; nộp 21/12/2026). Chỉ đọc abstract nên đây là **tái dựng tường
minh**, không phải phương pháp/số liệu của bài báo: tensor dự đoán
`p[m][f]` (mô hình m, fold f), bất đồng = phương sai giữa các trung bình
mô hình, stacking lồi trên lưới simplex hữu tỉ (oracle của lưới), phạt
`lambda * phương sai fold của dự đoán đã stack` theo tinh thần SCADA,
router co rút một tham số làm baseline. Mọi đẳng thức kiểm chứng với dư
đúng bằng 0.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 23 test
python3 benchmarks/benchmark.py            # 8 bảng số liệu
```

## Phát hiện chính (số liệu từ benchmark)

1. **Mù 1 — bias chung vô hình tuyệt đối.** Mọi mô hình cùng lệch `b`:
   disagreement = 0 và tổng phương sai tensor = 0 trong khi sai số bình
   phương = `b^2` tuỳ ý lớn (b=4 cho 16,0). Thêm spread cố định 1/2 cũng
   không lộ: disagreement giữ nguyên 1/6 khi bias đi 0 → 3, sai số 0 → 9.
   Trên dữ liệu scaffold, disagreement train/test **giống hệt nhau**
   (0,010643) dù MSE nhảy 0,002683 → 0,225340 (84 lần): dịch chuyển thuần
   bias không để lại dấu vết nào trong disagreement.
2. **Mù 2 — triệt tiêu fold sau stacking.** Hai mô hình dao động ngược dấu
   theo fold với biên độ swing: phương sai trong-mô-hình (within) =
   2·swing²/3 (swing=2 cho 2,667) nhưng phương sai fold của dự đoán stack
   đều = **đúng 0**; cùng dấu thì bằng swing² (4,0). Triệt tiêu phụ thuộc
   trọng số: (1/2,1/2,0) vẫn triệt tiêu, (3/4,1/4,0) cho 1/4. Thành phần
   within của ANOVA là nơi duy nhất còn thấy dao động này: dưới shift nó
   tăng 12,6 lần (0,019524 → 0,245761) trong khi disagreement đứng yên.
3. **Stacking tối ưu trên train thua trung bình đều dưới shift.** Trọng số
   oracle lưới 1/24 là (7/12, 3/8, 1/24), hiệu dụng 2,07 mô hình: train
   MSE 0,001921 so đều 0,002683 (−28%), nhưng test dịch chuyển 0,250618 so
   đều 0,225340 (+11%). Mô hình đơn tốt nhất trên train (0,002909) cũng
   không phải mô hình đơn tốt nhất trên test (mô hình 1: 0,123027, tệ nhất
   trên train) — thứ hạng mô hình đảo ngược dưới shift.
4. **Phạt độ nhạy fold chỉ sửa một phần.** Tăng lambda 0 → 16 dời trọng số
   về phía đều hơn (hiệu dụng 2,07 → 2,46), test MSE 0,250618 → 0,240334,
   nhưng vẫn thua đều (0,225340) và bão hoà từ lambda=16. Phạt fold không
   thay được việc căn chỉnh bias chung — đúng hai điểm mù khác nhau cần
   hai cơ chế khác nhau.
5. **AUROC của disagreement sụp dưới contamination mù.** Không có mẫu mù:
   AUROC dự đoán sai số lớn = 1,000. Trộn mẫu bias chung (disagreement 0,
   sai số lớn): 20% mẫu mù → 0,667; 33% → 0,500 (ngang đoán mò); 50% →
   0,333; 60% → 0,250 — **dưới mức đoán mò**, tín hiệu bất đồng thành
   chống tương quan với sai số.
6. **Khoảng min-max sụp coverage theo bậc thang.** Bias 0: coverage 100%,
   interval score 0,630. Bias 1/2: coverage 0% (score 1,880), nới khoảng
   1,5 lần khôi phục 100% và score tốt hơn cả khoảng gốc (0,945). Bias 1:
   nới 2 lần vẫn coverage 0%, nới 3 lần mới đạt 83,3%. Ngược lại khi fold
   swing lớn (khoảng tự rộng) coverage giữ 100% bất chấp bias — độ rộng
   do dao động fold che được bias nhưng trả bằng interval score.
7. **Parsimony gần như miễn phí ở đầu trên, đắt ở đầu dưới.** Giới hạn số
   mô hình hiệu dụng ≤1 / 1,5 / 2 / 2,5 / 3 cho train MSE tốt nhất
   0,002909 / 0,002079 / 0,001939 / 0,001921 / 0,001921: từ 2,5 lên 3 mô
   hình hiệu dụng không mua thêm gì, nhưng ép về 1 mô hình tốn +51% MSE.
   Lưới trọng số bước 1/20 không chứa trọng số đều 1/3 (231 điểm) trong
   khi bước 1/24 chứa (325 điểm) — oracle lưới thô có thể "thua đều" chỉ
   vì đều không nằm trên lưới.
8. **Census ngẫu nhiên:** 60 dataset × 16 mẫu tensor hữu tỉ ngẫu nhiên có
   bias chung: dư phân rã ANOVA lớn nhất đúng 0 mọi mẫu; 211/960 mẫu
   (22,0%) là điểm mù (disagreement ≤ 0,01 nhưng sai số bình phương > 1/4);
   stacking thắng đều trên chính train của nó với gain trung vị 0,025,
   tối đa 0,120 — gain trên train không nói gì về dưới shift (mục 3).

## Cấu trúc

- `doubleblind/core.py` — thống kê hữu tỉ chính xác, phân rã ANOVA,
  stacking oracle lưới + phạt fold, router co rút, AUROC/interval score
  chính xác, các bộ dựng kịch bản tất định (bias chung, dao động fold,
  scaffold shift).
- `tests/test_doubleblind.py` — 23 test: đẳng thức ANOVA trên tensor ngẫu
  nhiên, hai điểm mù dạng đóng, stacking/phạt/parsimony, AUROC sụp theo
  contamination, coverage khoảng.
- `benchmarks/benchmark.py` — 8 bảng số liệu ở trên.

## English summary

Exact rational (`Fraction`, standard library only) simulation of ensemble
uncertainty "double blindness", inspired by the abstract of
arXiv:2612.34657 (explicit reconstruction, not the paper's method).
Shared bias is perfectly invisible to disagreement (variance 0, squared
error arbitrary; disagreement identical train/test while MSE grows 84x
under scaffold shift), and opposite-sign fold swings cancel exactly after
uniform stacking (within-model variance 2·swing²/3, stacked fold variance
0). Grid-oracle stacking beats uniform averaging on train (−28% MSE) but
loses under shift (+11%); a fold-sensitivity penalty recovers only part
of the gap. Disagreement AUROC for large errors collapses from 1.000 to
0.250 as blind contamination reaches 60%, min-max interval coverage falls
off a cliff under bias, and parsimony above ~2.5 effective models is free
while forcing a single model costs +51% MSE.
