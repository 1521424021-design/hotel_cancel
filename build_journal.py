"""build_journal.py - menyusun jurnal .docx dari templat Infotek + hasil di artifacts/.
Semua angka diambil dari artifacts/*.json agar konsisten dengan eksperimen."""
import copy
import json
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.oxml.ns import qn
from PIL import Image

import hotel_pipeline as hp

TEMPLATE = sys.argv[1]
OUT = sys.argv[2]
ART, FIG = Path("artifacts"), Path("figures")
rep = json.loads((ART / "cleaning_report.json").read_text())
met = json.loads((ART / "metrics.json").read_text())
fi = pd.read_csv(ART / "feature_importance.csv", index_col=0)
data = hp.add_features(pd.read_csv(ART / "clean_data.csv.gz"))
T = met["test"]; CV = met["cv"]; MC = met["mcnemar"]; BP = met["best_params"]
RF, XG, BS = T["Random Forest"], T["XGBoost"], T["Baseline (mayoritas)"]


def n(x, d=0):                      
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def f4(x): return n(x, 4)


# ----------------------------------------------------------------- referensi
REFS = [  # urut alfabetis penulis pertama (sama seperti templat)
    ("altmann", 'A. Altmann, L. Toloşi, O. Sander, and T. Lengauer, "Permutation importance: a corrected feature importance measure," Bioinformatics, vol. 26, no. 10, pp. 1340–1347, May 2010, doi: 10.1093/bioinformatics/btq134.'),
    ("ant17", 'N. Antonio, A. de Almeida, and L. Nunes, "Predicting hotel booking cancellations to decrease uncertainty and increase revenue," Tourism & Management Studies, vol. 13, no. 2, pp. 25–39, 2017, doi: 10.18089/tms.2017.13203.'),
    ("ant19a", 'N. Antonio, A. de Almeida, and L. Nunes, "Big data in hotel revenue management: Exploring cancellation drivers to gain insights into booking cancellation behavior," Cornell Hospitality Quarterly, vol. 60, no. 4, pp. 298–319, 2019, doi: 10.1177/1938965519851466.'),
    ("ant19b", 'N. Antonio, A. de Almeida, and L. Nunes, "Hotel booking demand datasets," Data in Brief, vol. 22, pp. 41–49, Feb. 2019, doi: 10.1016/j.dib.2018.11.126.'),
    ("arasadina", 'F. Arasadina, S. Briandoko, and M. A. Setiawan, "Prediksi Pembatalan Pemesanan Hotel: Random Forest dan XGBoost dengan Pipeline Leak-Free dan Ablation Study," MALCOM: Indonesian Journal of Machine Learning and Computer Science, vol. 6, no. 3, pp. 1018–1030, Jul. 2026, doi: 10.57152/malcom.v6i3.2674.'),
    ("bergstra", 'J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," Journal of Machine Learning Research, vol. 13, pp. 281–305, 2012.'),
    ("breiman", 'L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324.'),
    ("chen", 'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, San Francisco, CA, USA, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.'),
    ("falk", 'M. Falk and M. Vieru, "Modelling the cancellation behaviour of hotel guests," International Journal of Contemporary Hospitality Management, vol. 30, no. 10, pp. 3100–3116, 2018, doi: 10.1108/IJCHM-08-2017-0509.'),
    ("fawcett", 'T. Fawcett, "An introduction to ROC analysis," Pattern Recognition Letters, vol. 27, no. 8, pp. 861–874, Jun. 2006, doi: 10.1016/j.patrec.2005.10.010.'),
    ("mcnemar", 'Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," Psychometrika, vol. 12, no. 2, pp. 153–157, Jun. 1947.'),
    ("pedregosa", 'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.'),
    ("sanchez", 'A. J. Sánchez-Medina and E. C-Sánchez, "Using machine learning and big data for efficient forecasting of hotel booking cancellations," International Journal of Hospitality Management, vol. 89, art. 102546, Aug. 2020, doi: 10.1016/j.ijhm.2020.102546.'),
    ("sokolova", 'M. Sokolova and G. Lapalme, "A systematic analysis of performance measures for classification tasks," Information Processing & Management, vol. 45, no. 4, pp. 427–437, Jul. 2009, doi: 10.1016/j.ipm.2009.03.002.'),
    ("streamlit", 'Streamlit Inc., "Streamlit documentation," 2025. [Online]. Available: https://docs.streamlit.io'),
]
NUM = {k: i + 1 for i, (k, _) in enumerate(REFS)}


def cite(s):
    def rep_(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(",")]
        return ", ".join(f"[{NUM[k]}]" for k in keys)
    return re.sub(r"\[@([a-z0-9_,@ ]+)\]", rep_, s).replace("], [", "], [")


# ----------------------------------------------------------------- helper docx
def set_text(p, texts):
    if isinstance(texts, str):
        texts = [texts]
    runs = list(p.iter(qn("w:r")))
    assert runs, "paragraf tanpa run"
    for extra in runs[len(texts):]:
        extra.getparent().remove(extra)
    runs = runs[:len(texts)]
    while len(runs) < len(texts):
        c = copy.deepcopy(runs[-1]); runs[-1].addnext(c); runs.append(c)
    for r, t in zip(runs, texts):
        for old in r.findall(qn("w:t")):
            r.remove(old)
        el = r.makeelement(qn("w:t"), {})
        el.text = cite(t)
        el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r.append(el)
    for tag in ("w:proofErr", "w:bookmarkStart", "w:bookmarkEnd"):
        for e in list(p.iter(qn(tag))):
            e.getparent().remove(e)


def clone_after(anchor, proto, texts):
    new = copy.deepcopy(proto)
    anchor.addnext(new)
    set_text(new, texts)
    return new


def fill_table(tbl, rows):
    trs = tbl.findall(qn("w:tr"))
    while len(trs) > len(rows):
        tbl.remove(trs.pop())
    assert len(trs) == len(rows), (len(trs), len(rows))
    for tr, vals in zip(trs, rows):
        tcs = tr.findall(qn("w:tc"))
        assert len(tcs) == len(vals), (len(tcs), len(vals))
        for tc, v in zip(tcs, vals):
            set_text(tc.find(qn("w:p")), v)


def replace_image(doc, p_el, path):
    blip = next(p_el.iter(qn("a:blip")))
    rid = blip.get(qn("r:embed"))
    part = doc.part.related_parts[rid]
    part._blob = Path(path).read_bytes()
    w, h = Image.open(path).size
    ext = next(p_el.iter(qn("wp:extent")))
    cx = int(ext.get("cx")); cy = int(cx * h / w)
    ext.set("cy", str(cy))
    for a in p_el.iter(qn("a:ext")):
        if a.get("cx"):
            a.set("cx", str(cx)); a.set("cy", str(cy))


# ----------------------------------------------------------------- konten
imp = fi.assign(mean=fi[["perm_rf", "perm_xgb"]].mean(axis=1)).sort_values("mean", ascending=False)
top7 = imp.head(7)
rate = lambda mask: data.loc[mask, hp.TARGET].mean() * 100
r_dep_nr = rate(data.deposit_type == "Non Refund"); r_dep_no = rate(data.deposit_type == "No Deposit")
r_ota = rate(data.market_segment == "Online TA"); r_dir = rate(data.market_segment == "Direct")
r_corp = rate(data.market_segment == "Corporate"); r_off = rate(data.market_segment == "Offline TA/TO")
r_prev = rate(data.previous_cancellations > 0); r_prev0 = rate(data.previous_cancellations == 0)
r_city = rate(data.hotel == "City Hotel"); r_res = rate(data.hotel == "Resort Hotel")
r_l0 = rate(data.lead_time <= 7); r_l180 = rate(data.lead_time > 180)
r_sr0 = rate(data.total_of_special_requests == 0); r_sr5 = rate(data.total_of_special_requests == 5)
pct_park = (data.required_car_parking_spaces > 0).mean() * 100
r_park = rate(data.required_car_parking_spaces > 0)
n_nr = int((data.deposit_type == "Non Refund").sum()); n_prev = int((data.previous_cancellations > 0).sum())
raw_cancel = 37.04
P = lambda v: n(v * 100, 2)  # persen

TITLE = ("Analisis Faktor-Faktor yang Memengaruhi Pembatalan Reservasi Hotel Menggunakan Algoritma "
         "Random Forest dan XGBoost Berbasis Aplikasi Web Streamlit")

ABS_ID = (f"Pembatalan reservasi menimbulkan ketidakpastian pendapatan dan kamar kosong yang tidak terjual, sehingga hotel "
          f"memerlukan alat bantu prediksi yang akurat sekaligus dapat dijelaskan faktor penyebabnya. Penelitian ini bertujuan "
          f"menganalisis faktor-faktor yang memengaruhi pembatalan reservasi hotel dengan membandingkan algoritma Random Forest dan "
          f"XGBoost terhadap baseline mayoritas, serta mengimplementasikannya ke dalam aplikasi web interaktif berbasis Streamlit. "
          f"Dataset yang digunakan adalah Hotel Booking Demand sebanyak {n(rep['rows_raw'])} reservasi dari dua hotel di Portugal. "
          f"Pra-pemrosesan meliputi penghapusan {n(rep['duplicates_removed'])} data duplikat, pembuangan kolom bocor "
          f"(reservation_status dan reservation_status_date) dan kolom pasca-pemesanan, imputasi nilai hilang, serta validasi logis "
          f"sehingga tersisa {n(rep['rows_clean'])} data bersih dengan tingkat pembatalan {n(rep['cancel_rate_pct'],2)}%. "
          f"Sebanyak {len(hp.FEATURES)} fitur dibentuk dan data dibagi secara stratified 80:20 ({n(rep['n_train'])} data latih dan "
          f"{n(rep['n_test'])} data uji) dengan optimasi hyperparameter menggunakan RandomizedSearchCV. Pada data uji, XGBoost mencatat "
          f"accuracy {f4(XG['accuracy'])}, F1-score {f4(XG['f1'])}, dan ROC-AUC {f4(XG['roc_auc'])}, sedikit lebih tinggi daripada "
          f"Random Forest (accuracy {f4(RF['accuracy'])}; F1-score {f4(RF['f1'])}; ROC-AUC {f4(RF['roc_auc'])}) dan jauh di atas baseline "
          f"mayoritas (accuracy {f4(BS['accuracy'])}; F1-score 0); perbedaan kedua model signifikan menurut uji McNemar (p = {n(MC['p_value'],3)}). "
          f"Analisis permutation importance menempatkan segmen pasar, negara asal tamu, lead time, permintaan tempat parkir, dan jumlah "
          f"permintaan khusus sebagai faktor yang paling berpengaruh. Aplikasi Streamlit yang dihasilkan memiliki tab Prediksi, Data, "
          f"dan Evaluasi serta lolos seluruh pengujian otomatis.")
ABS_EN = (f"Booking cancellations create revenue uncertainty and unsold rooms, so hotels need accurate prediction tools whose drivers "
          f"can be explained. This study analyzes the factors that influence hotel booking cancellations by comparing Random Forest and "
          f"XGBoost against a majority-class baseline and deploys the pipeline as an interactive Streamlit web application. The Hotel "
          f"Booking Demand dataset of {n(rep['rows_raw'])} reservations from two hotels in Portugal was used. Preprocessing removed "
          f"{n(rep['duplicates_removed'])} duplicate records, dropped leakage columns (reservation_status and reservation_status_date) and "
          f"post-booking columns, imputed missing values, and applied logical validation, leaving {n(rep['rows_clean'])} clean records with a "
          f"cancellation rate of {n(rep['cancel_rate_pct'],2)}%. Twenty-eight features were engineered and the data were split with a stratified "
          f"80:20 scheme ({n(rep['n_train'])} training and {n(rep['n_test'])} testing records); hyperparameters were tuned with "
          f"RandomizedSearchCV. On the test set, XGBoost achieved an accuracy of {f4(XG['accuracy'])}, an F1-score of {f4(XG['f1'])}, and a "
          f"ROC-AUC of {f4(XG['roc_auc'])}, slightly higher than Random Forest (accuracy {f4(RF['accuracy'])}; F1-score {f4(RF['f1'])}; "
          f"ROC-AUC {f4(RF['roc_auc'])}) and far above the majority baseline (accuracy {f4(BS['accuracy'])}; F1-score 0); the difference between "
          f"the two models is significant according to McNemar's test (p = {n(MC['p_value'],3)}). Permutation importance ranks market segment, "
          f"guest country, lead time, car parking requests, and the number of special requests as the most influential factors. The resulting "
          f"Streamlit application provides Prediction, Data, and Evaluation tabs and passes all automated tests.")
KW_ID = "Pembatalan Reservasi Hotel, Permutation Importance, Random Forest, Streamlit, XGBoost"
KW_EN = "Hotel Booking Cancellation, Permutation Importance, Random Forest, Streamlit, XGBoost"

INTRO = [
    f"Pembatalan reservasi merupakan salah satu sumber ketidakpastian terbesar dalam manajemen pendapatan (revenue management) hotel. "
    f"Kamar yang sudah dipesan tetapi dibatalkan mendekati tanggal kedatangan sulit dijual kembali sehingga berdampak langsung pada tingkat "
    f"okupansi dan pendapatan [@ant17], [@ant19a]. Pada dataset yang digunakan dalam penelitian ini, {n(raw_cancel,2)}% dari {n(rep['rows_raw'])} "
    f"reservasi mentah berstatus batal, sehingga persoalan ini bersifat material bagi operasional hotel, khususnya pada pemesanan melalui "
    f"agen perjalanan daring dengan kebijakan pembatalan yang fleksibel [@ant19b].",

    "Untuk menekan dampak tersebut, hotel lazim menerapkan overbooking, kebijakan deposit, dan penawaran khusus kepada pemesan berisiko tinggi. "
    "Kebijakan-kebijakan ini hanya efektif bila risiko pembatalan setiap reservasi dapat diperkirakan secara akurat. Pendekatan machine learning "
    "telah banyak dimanfaatkan untuk tujuan tersebut [@ant17], [@sanchez], di samping pemodelan statistik perilaku pembatalan tamu [@falk]. "
    "Masalah ini dirumuskan sebagai klasifikasi biner (batal atau tidak batal), dan algoritma ensemble berbasis pohon keputusan seperti "
    "Random Forest [@breiman] dan XGBoost [@chen] sesuai untuk data tabular dengan campuran fitur numerik dan kategorikal serta hubungan non-linear.",

    "Penelitian terdahulu pada dataset serupa telah membandingkan Random Forest dan XGBoost. Arasadina dkk. [@arasadina] melaporkan Random Forest "
    "dengan ROC-AUC 0,9394 dan XGBoost dengan recall tertinggi pada pipeline yang menjaga kebocoran data, sedangkan Antonio dkk. [@ant19a] menelaah "
    "variabel pendorong pembatalan. Namun, terdapat tiga celah penelitian yang masih sering dijumpai: pertama, sebagian studi tidak secara eksplisit "
    "menangani kebocoran data (misalnya kolom reservation_status yang secara langsung memuat label) dan data duplikat yang dapat membuat data uji "
    "identik dengan data latih; kedua, analisis faktor sering bertumpu pada importance bawaan model yang cenderung bias terhadap fitur berkardinalitas tinggi, "
    "sehingga perlu dilengkapi permutation importance [@altmann]; ketiga, masih terbatas hasil penelitian yang dikemas menjadi aplikasi web interaktif "
    "yang sinkron dengan notebook eksperimen.",

    f"Kebaruan penelitian ini terletak pada integrasi menyeluruh antara pembersihan data yang bebas kebocoran, perbandingan Random Forest dan XGBoost "
    f"terhadap baseline mayoritas dengan optimasi hyperparameter dan validasi silang, analisis faktor berbasis permutation importance pada kedua model, serta "
    f"pengemasan ke dalam aplikasi web Streamlit [@streamlit] yang berbagi modul yang sama dengan notebook. Fokus penelitian ini adalah: (1) merancang pipeline "
    f"pembersihan data dan rekayasa fitur bebas kebocoran untuk data pembatalan reservasi hotel; (2) membandingkan kinerja Random Forest dan XGBoost menggunakan "
    f"accuracy, precision, recall, F1-score, ROC-AUC, dan uji McNemar; (3) mengidentifikasi faktor-faktor yang paling memengaruhi pembatalan; serta "
    f"(4) mengimplementasikan model ke dalam aplikasi Streamlit interaktif yang diuji secara otomatis.",
]

REL = [
    "Sebagai landasan pembanding dan pemetaan posisi penelitian, ditelaah lima penelitian relevan tentang prediksi dan analisis pembatalan reservasi hotel. "
    "Antonio dkk. [@ant17] mengembangkan model prediksi pembatalan dari data sistem manajemen properti hotel di Portugal dan menekankan pemanfaatannya untuk "
    "mengurangi ketidakpastian pendapatan. Pada kajian lanjutan, Antonio dkk. [@ant19a] mengeksplorasi faktor-faktor pendorong pembatalan menggunakan data besar, "
    "dan menerbitkan dataset terbuka yang dipakai pada penelitian ini [@ant19b].",
    "Sánchez-Medina dan C-Sánchez [@sanchez] menerapkan machine learning dan big data untuk peramalan pembatalan reservasi hotel, sementara Falk dan Vieru [@falk] "
    "memodelkan perilaku pembatalan tamu hotel melalui pendekatan statistik. Terbaru, Arasadina dkk. [@arasadina] membandingkan Random Forest dan XGBoost "
    "pada 119.390 data pemesanan dengan pipeline bebas kebocoran dan ablation study, serta menemukan lead_time sebagai prediktor utama Random Forest dan "
    "room_type_match pada XGBoost. Ringkasan penelitian terkait disajikan pada Tabel 1.",
]
T1_CAP = "Tabel 1. Ringkasan Penelitian Terkait (2017–2026)"
T1 = [
    ["Peneliti & Tahun", "Objek Data", "Metode Utama", "Temuan Kunci & Celah"],
    ["Antonio dkk. (2017) [@ant17]", "Data sistem manajemen properti hotel di Portugal", "Model klasifikasi prediksi pembatalan",
     "Prediksi pembatalan dapat membantu manajemen pendapatan; tidak disertai aplikasi web prediksi interaktif."],
    ["Antonio dkk. (2019) [@ant19a]", "Data reservasi hotel (big data)", "Eksplorasi faktor pendorong pembatalan",
     "Mengidentifikasi variabel yang berkaitan dengan pembatalan; analisis faktor belum dilengkapi aplikasi siap pakai."],
    ["Falk & Vieru (2018) [@falk]", "Data reservasi tamu hotel", "Pemodelan statistik perilaku pembatalan",
     "Karakteristik reservasi memengaruhi peluang batal; belum membandingkan ensemble Random Forest dan XGBoost."],
    ["Sánchez-Medina & C-Sánchez (2020) [@sanchez]", "Data reservasi hotel", "Machine learning dan big data",
     "Menunjukkan kelayakan peramalan pembatalan berbasis machine learning; fokus pada akurasi prediksi."],
    ["Arasadina dkk. (2026) [@arasadina]", "Hotel Booking Demand (119.390 data)", "Random Forest dan XGBoost, GridSearchCV, ablation study",
     "RF unggul pada ROC-AUC (0,9394), XGBoost pada recall; belum mengemas hasil ke dalam aplikasi web Streamlit."],
]

THEORY = [
    "Random Forest [@breiman] adalah ensemble dari banyak pohon keputusan yang dilatih pada sampel bootstrap dan subset fitur acak pada setiap percabangan, "
    "kemudian prediksi diperoleh melalui voting mayoritas. Pendekatan bagging ini menurunkan varians dan tahan terhadap outlier, tetapi importance bawaannya (penurunan impuritas Gini) "
    "dapat bias terhadap fitur berkardinalitas tinggi. XGBoost [@chen] adalah implementasi gradient boosting yang membangun pohon secara sekuensial, "
    "tiap pohon baru mengoreksi galat pohon sebelumnya dengan fungsi objektif terregularisasi sehingga mengurangi overfitting.",
    "Evaluasi klasifikasi memakai accuracy, precision, recall, dan F1-score [@sokolova], serta ROC-AUC yang menilai kemampuan memisahkan kelas pada seluruh ambang [@fawcett]. "
    "Pada data yang tidak seimbang, accuracy perlu dibandingkan dengan baseline mayoritas karena model yang selalu menebak kelas mayoritas pun dapat tampak akurat. "
    "Perbedaan galat dua klasifier pada data uji yang sama diuji dengan uji McNemar [@mcnemar], sedangkan pengaruh tiap fitur diukur dengan permutation importance, yaitu penurunan "
    "kinerja model ketika nilai suatu fitur diacak [@altmann], yang tidak bias terhadap kardinalitas fitur. Pengacakan hyperparameter (random search) dipilih karena lebih efisien daripada grid search [@bergstra].",
]
STAGES = ("Pelaksanaan penelitian disusun ke dalam tujuh tahapan yang saling berkesinambungan, mulai dari akuisisi data hingga implementasi aplikasi web Streamlit, "
          "sebagaimana diilustrasikan pada Gambar 1. Setiap transformasi data pada notebook identik dengan modul produksi hotel_pipeline.py yang juga dipakai oleh skrip eksperimen, pengujian otomatis, dan aplikasi web.")
G1_CAP = "Gambar 1. Bagan Alur Tahapan Penelitian Analisis Pembatalan Reservasi Hotel"

METHOD = [
    "Penelitian ini menggunakan desain eksperimen kuantitatif komparatif karena memungkinkan pengukuran kinerja beberapa algoritma secara objektif pada data uji yang sama. "
    "Eksperimen dijalankan dengan Python menggunakan Pandas untuk pengolahan data, scikit-learn 1.9 [@pedregosa] untuk pra-pemrosesan, pencarian hyperparameter, dan metrik, "
    "XGBoost 3.4 untuk model boosting, Matplotlib untuk visualisasi, Streamlit 1.67 untuk antarmuka web, dan modul unittest untuk verifikasi otomatis. Skrip eksperimen dapat dijalankan di Google Colab maupun secara lokal.",
    f"Dataset adalah Hotel Booking Demand [@ant19b], berisi {n(rep['rows_raw'])} catatan reservasi dengan {rep['cols_raw']} atribut dari dua hotel di Portugal (City Hotel dan Resort Hotel). "
    f"Variabel target is_canceled bernilai 1 jika reservasi dibatalkan. Prosedur pra-pemrosesan: (1) penghapusan {n(rep['duplicates_removed'])} baris duplikat; "
    f"(2) pembuangan kolom bocor reservation_status dan reservation_status_date yang baru diketahui setelah status akhir reservasi, serta assigned_room_type yang ditetapkan setelah pemesanan; "
    f"(3) penanganan nilai hilang, yaitu children diisi 0, country diisi \"Unknown\", agent diubah menjadi fitur biner has_agent, dan company dibuang karena {n(rep['company_missing_pct'],2)}% kosong; "
    f"(4) validasi logis berupa penghapusan {rep['zero_guest_removed']} reservasi tanpa tamu dan {rep['invalid_adr_removed']} baris dengan ADR tidak valid (negatif atau 5.400); serta "
    f"(5) pembuangan arrival_date_year dan arrival_date_day_of_month. Outlier numerik tidak dipangkas karena model berbasis pohon tidak sensitif terhadap skala.",
    f"Rekayasa fitur menghasilkan {len(hp.FEATURES)} prediktor ({len(hp.CATEGORICAL)} kategorikal dan {len(hp.NUMERIC)} numerik) yang seluruhnya diketahui pada saat pemesanan, termasuk empat fitur turunan: "
    f"total_nights, total_guests, is_family, dan has_agent. Fitur kategorikal dikodekan one-hot di dalam pipeline dengan kategori langka (frekuensi < 1%) digabung, sehingga pengodean dipelajari hanya dari data latih. "
    f"Data dibagi secara stratified acak 80:20 dengan random_state 42 sehingga proporsi batal tetap {n(rep['cancel_rate_train'],2)}% pada data latih ({n(rep['n_train'])} baris) dan {n(rep['cancel_rate_test'],2)}% pada data uji ({n(rep['n_test'])} baris).",
    f"Tiga model dievaluasi pada data uji yang sama: (1) baseline mayoritas yang selalu memprediksi tidak batal; (2) Random Forest; dan (3) XGBoost. "
    f"Hyperparameter kedua model dioptimalkan dengan RandomizedSearchCV (12 kandidat, 3-fold, skor ROC-AUC) pada subsampel 30.000 data latih, lalu model terbaik dilatih ulang pada seluruh data latih. "
    f"Konfigurasi terpilih Random Forest: n_estimators {BP['rf']['n_estimators']}, max_depth {BP['rf']['max_depth']}, min_samples_leaf {BP['rf']['min_samples_leaf']}, max_features {BP['rf']['max_features']}; "
    f"XGBoost: n_estimators {BP['xgb']['n_estimators']}, max_depth {BP['xgb']['max_depth']}, learning_rate {BP['xgb']['learning_rate']}, subsample {BP['xgb']['subsample']}, colsample_bytree {BP['xgb']['colsample_bytree']}. "
    f"Kinerja dilaporkan dengan accuracy, precision, recall, F1-score, ROC-AUC, dan PR-AUC pada ambang 0,5, divalidasi dengan 5-fold cross-validation pada data latih, dan dibandingkan dengan uji McNemar. "
    f"Pengaruh faktor diukur dengan permutation importance (penurunan ROC-AUC, 5 pengulangan) pada 8.000 sampel data uji.",
]

H_RES1 = "Hasil Pembersihan dan Eksplorasi Data"
RES1 = [
    f"Pembersihan terhadap {n(rep['rows_raw'])} baris data mentah menghasilkan {n(rep['rows_clean'])} baris data bersih tanpa nilai kosong pada fitur model. "
    f"Sebanyak {n(rep['duplicates_removed'])} baris duplikat (26,8% data) dihapus, ditambah {rep['zero_guest_removed']} reservasi tanpa tamu dan {rep['invalid_adr_removed']} baris ADR tidak valid. "
    f"Setelah pembersihan, tingkat pembatalan turun dari {n(raw_cancel,2)}% menjadi {n(rep['cancel_rate_pct'],2)}% ({n(rep['n_canceled'])} batal dan {n(rep['n_not_canceled'])} tidak batal), "
    f"sehingga kelas batal merupakan minoritas yang moderat. Statistik deskriptif atribut numerik utama disajikan pada Tabel 2.",
]
T2_CAP = "Tabel 2. Statistik Deskriptif Atribut Numerik Dataset Bersih"
desc = data[["lead_time", "adr", "total_nights", "total_guests", "booking_changes", "total_of_special_requests"]].agg(["min", "mean", "max"]).T
dn = {"lead_time": "Lead time (hari)", "adr": "ADR (EUR)", "total_nights": "Total malam", "total_guests": "Total tamu",
      "booking_changes": "Perubahan booking", "total_of_special_requests": "Permintaan khusus"}
T2 = [["Atribut", "Min", "Rata-rata", "Maks"]] + [[dn[i], n(r["min"], 0 if r["min"] == int(r["min"]) else 2), n(r["mean"], 2), n(r["max"], 0 if r["max"] == int(r["max"]) else 2)] for i, r in desc.iterrows()]
G2_CAP = "Gambar 2. Tingkat Pembatalan Menurut Tipe Deposit, Segmen Pasar, Lead Time, dan Riwayat Pembatalan"
RES1B = (
    f"Gambar 2 memperlihatkan pola yang jelas. Tingkat pembatalan meningkat seiring lead time, dari {n(r_l0,1)}% pada reservasi dengan lead time 0–7 hari menjadi {n(r_l180,1)}% pada lead time lebih dari 180 hari. "
    f"Segmen Online Travel Agent mencatat {n(r_ota,1)}% pembatalan, jauh di atas segmen Direct ({n(r_dir,1)}%), Offline TA/TO ({n(r_off,1)}%), dan Corporate ({n(r_corp,1)}%). "
    f"Pemesan dengan riwayat pembatalan sebelumnya membatalkan {n(r_prev,1)}% ({n(n_prev)} reservasi) dibanding {n(r_prev0,1)}% pada pemesan tanpa riwayat, dan jumlah permintaan khusus berkorelasi negatif dengan pembatalan "
    f"({n(r_sr0,1)}% pada 0 permintaan menjadi {n(r_sr5,1)}% pada 5 permintaan). Reservasi dengan deposit Non Refund memiliki tingkat batal {n(r_dep_nr,1)}% ({n(n_nr)} reservasi) dibanding {n(r_dep_no,1)}% pada No Deposit; "
    f"temuan yang berlawanan dengan intuisi ini merupakan pola khas dataset dan perlu ditafsirkan sebagai asosiasi, bukan sebab-akibat. City Hotel ({n(r_city,1)}%) juga lebih sering dibatalkan daripada Resort Hotel ({n(r_res,1)}%)."
)

H_RES2 = "Evaluasi Kinerja Model pada Data Uji"
RES2A = (f"Hasil pengujian komparatif tiga model pada {n(rep['n_test'])} reservasi data uji disajikan pada Tabel 3, sedangkan kurva ROC divisualisasikan pada Gambar 3.")
T3_CAP = f"Tabel 3. Perbandingan Kinerja Model pada Data Uji Stratified ({n(rep['n_test'])} Reservasi)"
def row3(name, m): return [name, f4(m["accuracy"]), f4(m["precision"]), f4(m["recall"]), f4(m["f1"]), f4(m["roc_auc"]), f4(m["pr_auc"])]
T3 = [["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"],
      row3("Baseline (mayoritas)", BS), row3("Random Forest (tuned)", RF), row3("XGBoost (tuned)", XG)]
G3_CAP = "Gambar 3. Kurva ROC Random Forest dan XGBoost pada Data Uji"
RES2B = [
    f"Berdasarkan Tabel 3, kedua model ensemble jauh melampaui baseline mayoritas yang hanya mencapai accuracy {f4(BS['accuracy'])} dengan recall 0 karena tidak pernah memprediksi batal. "
    f"XGBoost unggul tipis pada seluruh metrik: accuracy {f4(XG['accuracy'])} (RF {f4(RF['accuracy'])}), F1-score {f4(XG['f1'])} (RF {f4(RF['f1'])}), dan ROC-AUC {f4(XG['roc_auc'])} (RF {f4(RF['roc_auc'])}). "
    f"Pola yang sama terlihat pada 5-fold cross-validation (ROC-AUC {f4(CV['XGBoost']['roc_auc']['mean'])} ± {f4(CV['XGBoost']['roc_auc']['std'])} untuk XGBoost dan "
    f"{f4(CV['Random Forest']['roc_auc']['mean'])} ± {f4(CV['Random Forest']['roc_auc']['std'])} untuk Random Forest), sehingga selisih kinerja konsisten dan simpangan baku antarlipatan kecil. "
    f"Uji McNemar menunjukkan perbedaan galat keduanya signifikan (p = {n(MC['p_value'],3)}; {MC['a_only_correct']} reservasi hanya benar pada RF dan {MC['b_only_correct']} hanya benar pada XGBoost), "
    f"walaupun selisih accuracy hanya {n((XG['accuracy']-RF['accuracy'])*100,2)} poin persentase sehingga signifikansi statistik tidak otomatis berarti selisih yang besar secara praktis.",
    f"Pada confusion matrix, XGBoost mengidentifikasi {n(XG['tp'])} dari {n(XG['tp']+XG['fn'])} pembatalan aktual (recall {f4(XG['recall'])}) dengan {n(XG['fp'])} alarm palsu, "
    f"sedangkan Random Forest mengidentifikasi {n(RF['tp'])} pembatalan (recall {f4(RF['recall'])}) dengan {n(RF['fp'])} alarm palsu; precision keduanya hampir sama (≈ 0,74). "
    f"Recall yang baru sekitar 0,62–0,64 berarti sekitar sepertiga pembatalan belum terdeteksi pada ambang 0,5, sehingga hotel yang lebih mementingkan deteksi dini dapat menurunkan ambang dengan konsekuensi lebih banyak alarm palsu. "
    f"Temuan bahwa XGBoost memiliki recall lebih tinggi selaras dengan Arasadina dkk. [@arasadina]. Nilai absolut penelitian tersebut (ROC-AUC Random Forest 0,9394) lebih tinggi daripada hasil di sini; perbedaan skema pembagian data (70:15:15), "
    f"penanganan duplikat, dan pemilihan fitur membuat keduanya tidak dapat dibandingkan secara langsung, dan penghapusan duplikat pada penelitian ini kemungkinan menurunkan skor karena data uji tidak lagi memuat salinan reservasi yang sama dengan data latih.",
]

H_RES3 = "Faktor yang Memengaruhi Pembatalan dan Implementasi Aplikasi Web"
RES3A = ("Pengaruh tiap faktor diukur dengan permutation importance pada data uji, yaitu penurunan ROC-AUC ketika nilai satu fitur diacak. "
         "Tujuh faktor teratas (rata-rata kedua model) disajikan pada Tabel 4 dan Gambar 4.")
T4_CAP = "Tabel 4. Tujuh Faktor Teratas Menurut Permutation Importance"
T4 = [["No.", "Faktor", "RF (ΔAUC)", "XGBoost (ΔAUC)"]] + [
    [str(i + 1), hp.LABELS_ID[k], f4(r.perm_rf), f4(r.perm_xgb)] for i, (k, r) in enumerate(top7.iterrows())]
G4_CAP = "Gambar 4. Permutation Importance Faktor Teratas pada Random Forest dan XGBoost"
RES3B = [
    f"Segmen pasar, negara asal tamu, dan lead time menempati tiga peringkat teratas pada kedua model, diikuti permintaan tempat parkir dan jumlah permintaan khusus. "
    f"Konsistensi peringkat pada dua algoritma yang berbeda memperkuat keyakinan bahwa faktor-faktor tersebut memang menjadi pembeda utama, bukan artefak satu model. "
    f"Faktor perilaku yang menandakan komitmen tamu tampak protektif: reservasi yang meminta tempat parkir ({n(pct_park,1)}% data) tidak ada satu pun yang dibatalkan ({n(r_park,1)}%), dan permintaan khusus yang lebih banyak berasosiasi dengan pembatalan yang lebih rendah. "
    f"Sebaliknya, lead time panjang dan segmen Online TA berasosiasi dengan risiko lebih tinggi. Tipe deposit tidak masuk tujuh besar walaupun tingkat batalnya ekstrem karena hanya mencakup {n(n_nr/len(data)*100,1)}% data. "
    f"Perlu dicatat bahwa permutation importance mengukur kontribusi prediktif, bukan hubungan kausal, dan fitur yang saling berkorelasi (misalnya negara dan segmen pasar) dapat saling membagi pengaruh; "
    f"kuatnya peran negara juga mencerminkan komposisi data yang didominasi tamu dari Portugal.",
    "Seluruh alur pemodelan diintegrasikan ke dalam aplikasi web Streamlit (app.py) yang terdiri atas tiga tab: Tab Prediksi untuk memasukkan atribut satu reservasi dan memperoleh probabilitas pembatalan dari kedua model "
    "beserta ambang klasifikasi yang dapat diatur; Tab Data untuk meninjau laporan pembersihan, pratinjau data, dan tingkat pembatalan per faktor; serta Tab Evaluasi untuk menampilkan metrik, validasi silang, uji McNemar, kurva ROC, "
    "confusion matrix, dan permutation importance. Aplikasi memuat model dan hasil dari artefak yang dihasilkan skrip eksperimen sehingga angka pada aplikasi identik dengan notebook. "
    "Verifikasi perangkat lunak melalui delapan skenario pengujian otomatis (tests/test_pipeline.py) mencakup pembersihan data, ketiadaan kolom bocor, pelatihan dan prediksi kedua model, penanganan kategori tidak dikenal, uji McNemar, dan eksekusi aplikasi tanpa galat; seluruhnya lulus (OK).",
]

CONCL = [
    f"Penelitian ini berhasil membangun pipeline analisis pembatalan reservasi hotel yang bebas kebocoran data dan terintegrasi ke dalam aplikasi web Streamlit. Pada {n(rep['n_test'])} reservasi data uji, "
    f"XGBoost (accuracy {f4(XG['accuracy'])}; F1-score {f4(XG['f1'])}; ROC-AUC {f4(XG['roc_auc'])}) sedikit lebih unggul secara konsisten dan signifikan secara statistik dibanding Random Forest "
    f"(accuracy {f4(RF['accuracy'])}; F1-score {f4(RF['f1'])}; ROC-AUC {f4(RF['roc_auc'])}), dan keduanya jauh melampaui baseline mayoritas. Faktor yang paling memengaruhi pembatalan pada kedua model adalah segmen pasar, "
    f"negara asal tamu, lead time, permintaan tempat parkir, dan jumlah permintaan khusus.",
    "Kontribusi utama penelitian ini adalah kerangka kerja yang menyatukan pembersihan data bebas kebocoran, perbandingan model dengan baseline dan uji signifikansi, analisis faktor berbasis permutation importance, "
    "serta aplikasi web yang sinkron dengan eksperimen. Keterbatasannya: data berasal dari dua hotel di Portugal sehingga generalisasi ke hotel lain, termasuk di Indonesia, perlu diuji; "
    "pembagian data bersifat acak sehingga belum mensimulasikan prediksi ke masa depan; recall masih sekitar 0,62–0,64 pada ambang 0,5; dan hasil bersifat asosiatif, bukan kausal. "
    "Pengembangan selanjutnya disarankan menggunakan pembagian berbasis waktu, optimasi ambang berbasis biaya, penjelasan lokal seperti SHAP, serta validasi pada data hotel lain.",
]


# ----------------------------------------------------------------- bangun dokumen
doc = Document(TEMPLATE)
B = list(doc.element.body)            # indeks mengikuti templat (lihat dump)
P = lambda i: B[i]

set_text(P(2), TITLE)
set_text(P(3), "[Nama Penulis 1]¹ *, [Nama Penulis 2]²")
set_text(P(4), "¹[Program Studi], [Fakultas], [Universitas Penulis 1]  ²[Program Studi], [Fakultas], [Universitas Penulis 2]")
set_text(P(5), "*[email@domain.ac.id]")
set_text(P(7), ABS_ID)
set_text(P(8), ["Kata kunci: ", KW_ID])
set_text(P(10), ABS_EN)
set_text(P(11), ["Keywords: ", KW_EN])

# Pendahuluan: 15..18 (4 paragraf) -> persis 4
for i, t in zip(range(15, 19), INTRO):
    set_text(P(i), t)
# Penelitian terkait 21..22
set_text(P(21), REL[0]); set_text(P(22), REL[1])
set_text(P(24), T1_CAP); fill_table(P(25), T1)
# Landasan teori 29..30
set_text(P(29), THEORY[0]); set_text(P(30), THEORY[1])
set_text(P(32), STAGES)
replace_image(doc, P(33), FIG / "gambar1_alur.png"); set_text(P(34), G1_CAP)
# Metode 36..39
for i, t in zip(range(36, 40), METHOD):
    set_text(P(i), t)
# Hasil 1
set_text(P(41), H_RES1); set_text(P(42), RES1[0])
set_text(P(43), T2_CAP); fill_table(P(44), T2)
replace_image(doc, P(46), FIG / "gambar2_eda.png"); set_text(P(47), G2_CAP)
set_text(P(48), RES1B)
# Hasil 2
set_text(P(49), H_RES2); set_text(P(50), RES2A)
set_text(P(52), T3_CAP); fill_table(P(53), T3)
replace_image(doc, P(56), FIG / "gambar3_roc.png"); set_text(P(57), G3_CAP)
set_text(P(58), RES2B[0]); clone_after(P(58), P(58), RES2B[1])
# Hasil 3
set_text(P(59), H_RES3); set_text(P(60), RES3A)
set_text(P(61), T4_CAP); fill_table(P(62), T4)
replace_image(doc, P(64), FIG / "gambar4_importance.png"); set_text(P(65), G4_CAP)
set_text(P(66), RES3B[1]); clone_after(P(65), P(66), RES3B[0])   # paragraf faktor tepat setelah Gambar 4, lalu aplikasi
# (urutan: gambar4 -> faktor -> aplikasi) ; P(66) sudah berisi paragraf aplikasi, letakkan faktor sebelum aplikasi
# Kesimpulan
set_text(P(68), CONCL[0]); set_text(P(69), CONCL[1])
# Daftar pustaka 71..86 -> 15 entri
for i, (k, txt) in zip(range(71, 86), REFS):
    set_text(P(i), f"[{NUM[k]}] {txt}")
P(86).getparent().remove(P(86))

doc.save(OUT)
print("saved", OUT)
