# Analisis Faktor Pembatalan Reservasi Hotel (Random Forest & XGBoost + Streamlit)

1. `pip install -r requirements.txt`
2. Taruh dataset di `data/hotel_bookings.csv` (Hotel Booking Demand, Antonio dkk. 2019)
3. `python run_experiment.py --tune`   -> membuat folder `artifacts/` (±5 menit)
4. `python make_figures.py`           -> gambar jurnal di `figures/`
5. `python -m unittest discover -s tests -v`
6. `streamlit run app.py`
7. `python build_journal.py <templat.docx> <keluaran.docx>`  -> jurnal otomatis dari artefak

Di Google Colab: unggah folder ini, jalankan `!pip install xgboost streamlit` lalu langkah 3.
