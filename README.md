# Mô hình học máy cho phân loại và dự đoán ung thư vú

Đồ án chuyên ngành – Khoa Công nghệ thông tin, Trường Kỹ thuật và Công nghệ.

Chương trình sử dụng 30 đặc trưng hình thái nhân tế bào để dự đoán khối u vú thuộc nhóm lành tính hoặc ác tính. Notebook so sánh bốn mô hình học máy trên bộ dữ liệu Breast Cancer Wisconsin (Diagnostic), viết tắt là WDBC.

[Hướng dẫn chạy](#chạy-chương-trình-trên-google-colab) · [Kết quả thực nghiệm](#kết-quả-thực-nghiệm) · [Tiến độ](#tiến-độ-thực-hiện)

## Thông tin tác giả

| Thông tin | Chi tiết |
|---|---|
| Sinh viên | Trương Truyền Phúc Minh |
| MSSV | 110123263 |
| Lớp | DA23TTD |
| Giảng viên hướng dẫn | ThS. Ngô Thanh Huy |
| Email | ttphucminh2005@gmail.com |
| Điện thoại | 0846011105 |

## Mã nguồn và tài liệu

| Tệp hoặc thư mục | Nội dung |
|---|---|
| [scr/Do_An_CN_PLUTV.ipynb](scr/Do_An_CN_PLUTV.ipynb) | Notebook huấn luyện, đánh giá và dự đoán |
| [scr/breast_cancer_wdbc.csv](scr/breast_cancer_wdbc.csv) | 569 mẫu có nhãn dùng để huấn luyện và đánh giá |
| [scr/du_lieu_du_doan_mau.csv](scr/du_lieu_du_doan_mau.csv) | Ba mẫu không kèm nhãn để kiểm thử chức năng dự đoán |
| [thesis/](thesis/) | Báo cáo Word trong `doc/`, bản PDF trong `pdf/` và tài liệu tham khảo trong `refs/` |

## Chạy chương trình trên Google Colab

Cần có trình duyệt, kết nối Internet và tài khoản Google. Notebook sử dụng Python, NumPy, pandas, Matplotlib, Seaborn và scikit-learn. Có thể chạy trực tiếp trên Colab mà không cần cài Python trên máy cá nhân.

1. Trên GitHub, chọn **Code → Download ZIP**, giải nén và mở thư mục `scr`.
2. Truy cập [Google Colab](https://colab.research.google.com/), chọn **File → Upload notebook** và mở `Do_An_CN_PLUTV.ipynb`.
3. Kết nối với môi trường thực thi và chạy lần lượt 11 ô lệnh từ trên xuống bằng **Shift + Enter**. Chờ mỗi ô chạy xong trước khi chuyển tiếp.
4. Khi chương trình yêu cầu tải tệp lên, chọn đúng CSV theo bảng dưới đây.

| Ô lệnh | Thao tác | Kết quả cần kiểm tra |
|---|---|---|
| 1–2 | Nạp thư viện và chọn `breast_cancer_wdbc.csv` ở ô 2 | 569 dòng, 32 cột gồm ID, nhãn và 30 đặc trưng |
| 3–4 | Chạy phần làm sạch và trực quan hóa dữ liệu | Không có bản ghi bị loại bỏ. Biểu đồ hiển thị 357 mẫu lành tính và 212 mẫu ác tính |
| 5–8 | Chia dữ liệu, kiểm định chéo, huấn luyện và đánh giá | 455 mẫu huấn luyện, 114 mẫu kiểm tra. Mô hình được chọn là Logistic Regression |
| 9 | Dự đoán năm mẫu đầu tiên của tập kiểm tra | Bốn mẫu đầu đúng, mẫu thứ năm bị dự đoán nhầm thành ác tính |
| 10 | Tạo và tải về `du_lieu_du_doan_mau.csv` | Tệp gồm ba dòng và 30 cột đặc trưng |
| 11 | Chọn tệp vừa tải về hoặc tệp mẫu cùng tên trong `scr/` | Nhãn dự đoán lần lượt là **lành tính, ác tính, lành tính** |

Nếu Colab khởi động lại phiên làm việc, hãy chạy lại các ô từ đầu để tạo lại mô hình trước khi dự đoán.

### Dự đoán với tệp CSV khác

Dùng tệp mẫu ở ô 10 làm khuôn. Giữ nguyên tên 30 cột và thay dữ liệu bằng các mẫu cần dự đoán, mỗi dòng tương ứng với một mẫu. Các giá trị phải là số hữu hạn, không để ô trống và không thêm các cột `id` hoặc `diagnosis`.

Khi mô hình vẫn còn trong phiên Colab, chỉ cần chạy lại ô 11 và chọn một tệp CSV mỗi lần. Nếu chương trình báo thừa cột `id` và `diagnosis`, hãy kiểm tra xem bạn có chọn nhầm tệp huấn luyện hay không.

## Kết quả thực nghiệm

Chương trình chia dữ liệu theo tỷ lệ 80/20, có phân tầng theo nhãn và đặt `random_state=42`. Lớp ác tính được mã hóa là 1, lớp lành tính là 0. Logistic Regression và SVM sử dụng StandardScaler trong Pipeline.

Mô hình được chọn theo Recall trung bình cao nhất qua kiểm định chéo Stratified 5-Fold trên tập huấn luyện. Nếu Recall bằng nhau, chương trình ưu tiên F1-score trung bình cao hơn.

| Mô hình | Recall trung bình 5-Fold | Accuracy trên tập kiểm tra | Recall trên tập kiểm tra | F1-score trên tập kiểm tra |
|---|---:|---:|---:|---:|
| Logistic Regression | **95,29%** | 96,49% | 92,86% | 95,12% |
| Decision Tree | 85,29% | 92,11% | 83,33% | 88,61% |
| Random Forest | 94,12% | 97,37% | 92,86% | 96,30% |
| SVM | 94,71% | 97,37% | 92,86% | 96,30% |

**Logistic Regression** được chọn vì đạt Recall trung bình cao nhất trong kiểm định chéo. Trên tập kiểm tra, mô hình nhận diện đúng 39 trong 42 mẫu ác tính. Ba mẫu trong tệp CSV minh họa được lấy từ chính tập kiểm tra nên chỉ dùng để kiểm thử chức năng đọc tệp và dự đoán.

Random Forest và SVM cùng đạt Accuracy 97,37% trên tập kiểm tra, cao hơn Logistic Regression (96,49%). Cả ba đều bỏ sót 3 mẫu ác tính. Logistic Regression phân loại nhầm 1 mẫu lành tính thành ác tính, còn hai mô hình kia không có lỗi này. Việc chọn mô hình dựa trên kiểm định chéo ở tập huấn luyện, trước khi so sánh kết quả trên tập kiểm tra.

## Tiến độ thực hiện

| Giai đoạn | Công việc đã hoàn thành |
|---|---|
| Tháng 10/2026 | Tìm hiểu bài toán phân loại, chọn bộ dữ liệu WDBC và kiểm tra dữ liệu đầu vào. |
| Tháng 11/2026 | Xây dựng bốn mô hình, so sánh bằng kiểm định chéo và đánh giá trên tập kiểm tra. |
| Tháng 12/2026 | Kiểm thử dự đoán từ CSV, đối chiếu kết quả với báo cáo, chuẩn bị slide và poster. |

## Nguồn dữ liệu

Wolberg và cộng sự (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). UCI Machine Learning Repository. Giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Bản CSV dùng trong đồ án có hàng tiêu đề. Tệp dự đoán mẫu chỉ giữ 30 đặc trưng của ba dòng đầu trong tập kiểm tra, đã bỏ ID và nhãn. Xem [mô tả các đặc trưng WDBC](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.names) để tra cứu ý nghĩa của từng cột.
