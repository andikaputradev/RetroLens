# RetroLens

**Kamera Retro dan Kanvas Gambar Berbasis Gestur Tangan (Computer Vision)**

RetroLens adalah aplikasi real time berbasis OpenCV dan MediaPipe Hand Landmarker yang mengubah kedua tangan pengguna menjadi alat kontrol kamera dan kanvas gambar. Bentuk huruf "L" dengan kedua tangan untuk membingkai foto bergaya retro, atau gunakan ujung telunjuk untuk menggambar langsung di udara.

## Daftar Isi

1. [Fitur Utama](#fitur-utama)
2. [Referensi Gestur](#referensi-gestur)
3. [Filter Lensa](#filter-lensa)
4. [Prasyarat Sistem](#prasyarat-sistem)
5. [Instalasi](#instalasi)
6. [Mengunduh Model Hand Landmarker](#mengunduh-model-hand-landmarker)
7. [Konfigurasi Sumber Kamera](#konfigurasi-sumber-kamera)
8. [Menjalankan Program](#menjalankan-program)
9. [Kontrol Keyboard](#kontrol-keyboard)
10. [Struktur Proyek](#struktur-proyek)
11. [Parameter dan Tuning](#parameter-dan-tuning)
12. [Catatan Teknis dan Keterbatasan](#catatan-teknis-dan-keterbatasan)
13. [Pemecahan Masalah](#pemecahan-masalah)
14. [Privasi dan Keamanan Jaringan](#privasi-dan-keamanan-jaringan)
15. [Potensi Pengembangan](#potensi-pengembangan)
16. [Kontribusi](#kontribusi)
17. [Lisensi](#lisensi)

## Fitur Utama

- **Mode LENSA**: bingkai foto dibentuk dengan gestur "L" pada kedua tangan (empat titik dari jempol dan telunjuk), dilacak dan dihaluskan antar frame, lalu diberi transformasi perspektif agar filter diterapkan tepat di dalam bingkai.
- **Tujuh filter lensa retro**: MONO, KONTRAS, FILM (grain dan bloom), GARIS (edge sketch), AMBANG (threshold Otsu), DITHER (ordered dithering Bayer 8x8), dan NEGATIF.
- **Auto capture**: foto tersimpan otomatis setelah bingkai ditahan diam selama beberapa detik, dengan indikator progres melingkar dan hitung mundur visual.
- **Indikator orientasi**: estimasi roll, pitch, dan yaw dari geometri bingkai ditampilkan secara real time.
- **Mode GAMBAR**: menggambar di udara menggunakan ujung telunjuk, dengan empat pilihan warna pena, smoothing pena, dan efek glow lembut pada kanvas.
- **Kontrol gestur untuk menghapus dan berpindah**: kepalan tangan menghapus kanvas, tanda peace menjeda gambar tanpa menghapus.
- **Transisi mode berbasis gestur tahan**: telunjuk menunjuk untuk masuk Mode GAMBAR, telapak terbuka untuk kembali ke Mode LENSA, keduanya memerlukan gestur ditahan stabil selama durasi tertentu agar tidak terpicu tidak sengaja.
- **Estetika visual retro global**: color grading LUT vintage, vignette, scanline halus, teks dengan aberasi kromatik, indikator REC berkedip, dan timestamp real time.
- **Streaming kamera asinkron**: pengambilan frame berjalan pada thread terpisah untuk mengurangi latensi, mendukung webcam lokal maupun stream MJPEG dari aplikasi kamera IP di HP.

## Referensi Gestur

### Mode LENSA

| Gestur | Aksi |
|---|---|
| Bentuk huruf L pada kedua tangan (jempol dan telunjuk terbuka, tiga jari lain tertekuk) | Memulai pelacakan bingkai foto |
| Lebarkan jarak kedua tangan | Membuka jendela bidik, filter lensa aktif diterapkan di dalam bingkai |
| Tahan bingkai tetap diam selama 3 detik | Foto otomatis tersimpan ke folder `foto/` |
| Telunjuk menunjuk dengan jempol tertekuk, tahan 2 detik | Berpindah ke Mode GAMBAR |

### Mode GAMBAR

| Gestur | Aksi |
|---|---|
| Telunjuk menunjuk, bertahan minimal 2 frame | Mulai menggambar mengikuti ujung telunjuk |
| Berhenti menunjuk selama 4 frame berturut turut | Berhenti menggambar |
| Kepalan tangan (semua jari tertekuk) | Menghapus seluruh kanvas |
| Tanda peace (telunjuk dan jari tengah terbuka) | Mode pindah, posisi pena bergerak tanpa menggambar |
| Telapak tangan terbuka penuh, tahan 2 detik | Berpindah kembali ke Mode LENSA |

## Filter Lensa

| Nama | Deskripsi Teknis |
|---|---|
| MONO | Grayscale dengan penguatan kontras adaptif (CLAHE) |
| KONTRAS | Grayscale CLAHE dengan kurva kontras kustom untuk look lebih dramatis |
| FILM | Grayscale CLAHE dengan grain prosedural bergilir dan efek bloom pada area highlight |
| GARIS | Deteksi tepi Canny yang dioverlay di atas gambar digelapkan, gaya sketsa garis |
| AMBANG | Threshold biner Otsu pada citra yang dihaluskan, hasil hitam putih murni |
| DITHER | Ordered dithering dengan matriks Bayer 8x8, gaya halftone retro |
| NEGATIF | Grayscale CLAHE yang diinversi |

Ganti filter aktif dengan tombol Spasi saat Mode LENSA berjalan.

## Prasyarat Sistem

- Python 3.10 atau 3.11 (MediaPipe secara resmi mendukung rentang 3.9 hingga 3.12).
- Webcam USB/internal, atau HP dengan aplikasi kamera IP (disarankan "IP Webcam" untuk Android).
- Model `hand_landmarker.task` (lihat bagian pengunduhan di bawah).
- Sistem operasi: Windows, Linux, atau macOS untuk pemrosesan penuh. Termux (Android) memiliki keterbatasan yang dijelaskan pada bagian instalasi.

## Instalasi

### Windows

```powershell
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Linux (Ubuntu/Debian dan turunannya)

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-venv python3-pip libgl1 libglib2.0-0
git clone https://github.com/andikaputradev/RetroLens
cd RetroLens
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Paket `libgl1` dan `libglib2.0-0` diperlukan agar OpenCV (`cv2.imshow`) dan MediaPipe tidak gagal dengan galat `ImportError: libGL.so.1`.

### macOS

```bash
brew install python@3.11
git clone https://github.com/andikaputradev/RetroLens
cd RetroLens
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Saat pertama kali dijalankan, macOS akan meminta izin akses kamera melalui System Settings, Privacy and Security, Camera. Izinkan aplikasi terminal atau IDE yang digunakan.

### Termux (Android/HP)

MediaPipe tidak menyediakan wheel resmi untuk lingkungan Android karena Termux menggunakan Bionic libc, bukan glibc/manylinux yang menjadi basis wheel resmi di PyPI. Akibatnya, `pip install mediapipe` akan gagal bila dijalankan langsung di Termux native. Tersedia dua pendekatan berikut.

**Pendekatan A, direkomendasikan: HP sebagai kamera IP, pemrosesan di komputer**

Ini adalah arsitektur yang sudah didesain oleh variabel `SUMBER` pada skrip.

1. Install aplikasi "IP Webcam" di HP Android (tersedia di Google Play Store).
2. Buka aplikasi, gulir ke bawah, tekan "Start server".
3. Catat alamat IP dan port yang ditampilkan, contohnya `192.168.1.11:8080`.
4. Pastikan HP dan komputer terhubung ke jaringan WiFi yang sama.
5. Ubah nilai `SUMBER` pada skrip menjadi `http://<IP_HP_ANDA>:8080/video`.
6. Jalankan skrip Python di komputer (Windows, Linux, atau macOS) mengikuti instruksi di atas. HP hanya bertugas sebagai sumber video, seluruh pemrosesan MediaPipe dan OpenCV berjalan di komputer.

**Pendekatan B, eksperimental: menjalankan penuh di Termux via proot distro**

Digunakan hanya bila seluruh pipeline, termasuk jendela tampilan, memang harus berjalan langsung di HP. Performa jauh lebih rendah dibanding komputer dan belum tentu stabil di semua chipset.

```bash
pkg update && pkg upgrade -y
pkg install -y proot-distro x11-repo
proot-distro install ubuntu
proot-distro login ubuntu
```

Di dalam Ubuntu (proot):

```bash
apt update && apt install -y python3 python3-pip python3-venv libgl1 libglib2.0-0
git clone https://github.com/andikaputradev/RetroLens
cd RetroLens
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Install aplikasi Termux:X11 dari F-Droid (bukan Play Store, versi Play Store sudah tidak dipelihara) sebagai server display, lalu sebelum menjalankan skrip:

```bash
export DISPLAY=:0
python3 retrolens.py
```

Akses kamera langsung Android dari dalam proot tidak tersedia secara native tanpa lapisan tambahan, sehingga Pendekatan A tetap lebih disarankan untuk penggunaan harian.

## Mengunduh Model Hand Landmarker

Windows (PowerShell/CMD):

```powershell
curl.exe -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Linux dan macOS:

```bash
curl -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Alternatif dengan wget di Linux:

```bash
wget -O hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

File `hand_landmarker.task` harus berada satu direktori dengan skrip utama, sesuai nilai variabel `MODEL` pada kode.

## Konfigurasi Sumber Kamera

Variabel `SUMBER` menentukan input video:

```python
SUMBER = "http://192.168.1.11:8080/video"   # stream IP dari aplikasi kamera HP
# SUMBER = 0                                 # webcam lokal atau Iriun/DroidCam
```

Untuk stream IP, ganti alamat sesuai IP dan port yang ditampilkan aplikasi kamera di HP Anda. Untuk webcam lokal, gunakan angka indeks perangkat (umumnya `0` untuk kamera utama).

## Menjalankan Program

```bash
python retrolens.py
```

Ganti `retrolens.py` dengan nama file skrip Anda yang sebenarnya bila berbeda.

## Kontrol Keyboard

| Tombol | Fungsi |
|---|---|
| q | Keluar dari program |
| Spasi | Ganti ke filter lensa berikutnya |
| m | Beralih manual antara Mode LENSA dan Mode GAMBAR |
| c | Bersihkan kanvas gambar |
| p | Ganti warna pena |
| s | Simpan tangkapan layar manual dari tampilan saat ini |
| d | Aktifkan atau nonaktifkan overlay mode debug |

## Struktur Proyek

```
retrolens/
├── retrolens.py
├── hand_landmarker.task
├── requirements.txt
├── README.md
└── foto/
    └── hasil tangkapan otomatis dan manual tersimpan di sini
```

Folder `foto/` dibuat otomatis oleh skrip saat pertama kali dijalankan.

## Parameter dan Tuning

| Konstanta | Nilai Default | Fungsi |
|---|---|---|
| `LEBAR`, `TINGGI` | 960, 540 | Resolusi jendela tampilan |
| `TAHAN_FOTO` | 3.0 detik | Durasi bingkai harus diam sebelum auto capture |
| `TAHAN_MODE` | 2.0 detik | Durasi gestur transisi harus ditahan untuk ganti mode |
| `HALUS` | 0.40 | Faktor smoothing eksponensial untuk posisi bingkai |
| `MIN_BUKA` | 120 px | Diagonal minimum bingkai agar dianggap terbuka |
| `GOYANG` | 9 px | Ambang pergeseran maksimum sebelum timer diam direset |
| `MULAI_BUTUH` | 2 frame | Debounce untuk mulai menggambar |
| `HENTI_BUTUH` | 4 frame | Debounce untuk berhenti menggambar |
| `HALUS_PENA` | 0.5 | Faktor smoothing posisi ujung pena |
| `LOMPAT_MAKS` | 160 px | Ambang lompatan posisi pena agar tidak membentuk garis putus tidak wajar |
| `AMBANG_JARI` | 1.12 | Rasio jarak untuk deteksi jari terbuka (telunjuk hingga kelingking) |
| `AMBANG_JEMPOL` | 1.15 | Rasio jarak untuk deteksi jempol terbuka |

## Catatan Teknis dan Keterbatasan

- **Backend kamera lokal**: kode menggunakan `cv2.CAP_DSHOW` saat `SUMBER` berupa indeks integer. Backend ini spesifik Windows. Pada Linux dan macOS, ganti menjadi `cv2.CAP_V4L2` (Linux) atau `cv2.CAP_AVFOUNDATION` (macOS), atau hapus argumen backend agar OpenCV memilih backend default sesuai platform.
- **Versi MediaPipe**: MediaPipe baru merilis versi mayor 1.0.0 pada akhir Juli 2026 setelah lama berada di seri 0.10.x, termasuk perubahan pada konvensi namespace API Tasks. Pola impor `from mediapipe.tasks.python import vision` yang dipakai skrip ini masih sesuai dokumentasi resmi terbaru, namun disarankan menguji terlebih dahulu sebelum upgrade ke 1.0.0 pada lingkungan produksi. `requirements.txt` menyertakan batas atas versi sebagai langkah pencegahan.
- **Ketergantungan pencahayaan**: akurasi deteksi jari terbuka/tertutup bergantung pada kontras tangan terhadap latar dan pencahayaan yang memadai.
- **Beban komputasi**: resolusi 960x540 dengan deteksi dua tangan berjalan lancar pada CPU modern kelas menengah ke atas. Perangkat dengan CPU terbatas (termasuk skenario Termux Pendekatan B) dapat mengalami FPS rendah.
- Dokumentasi ini tidak mengklaim kode "sepenuhnya aman" atau bebas galat pada seluruh kondisi lingkungan; pengujian pada perangkat target tetap diperlukan sebelum penggunaan produksi.

## Pemecahan Masalah

| Gejala | Kemungkinan Penyebab | Solusi |
|---|---|---|
| `Kamera gagal dibuka` | IP salah, HP dan komputer beda jaringan, atau server IP Webcam belum aktif | Pastikan satu jaringan WiFi, cek ulang IP dan port, pastikan tombol "Start server" sudah ditekan di HP |
| Jendela tidak muncul di Linux/Termux | Tidak ada X server aktif | Jalankan dengan display server aktif, atau di Termux gunakan Termux:X11 dan set `DISPLAY=:0` |
| `ImportError: libGL.so.1` | Library sistem OpenGL belum terpasang di Linux | `sudo apt install libgl1 libglib2.0-0` |
| Deteksi tangan tidak stabil | Pencahayaan kurang, jarak tangan terlalu jauh dari kamera | Perbaiki pencahayaan, dekatkan tangan ke kamera, hindari latar belakang ramai |
| FPS rendah | Resolusi terlalu tinggi untuk perangkat, CPU terbatas | Turunkan `LEBAR`/`TINGGI`, tutup aplikasi lain, gunakan komputer dengan CPU lebih kuat |
| `pip install mediapipe` gagal di Termux | Tidak ada wheel resmi untuk Android/Bionic libc | Gunakan Pendekatan A (HP sebagai kamera IP saja) |

## Privasi dan Keamanan Jaringan

- Stream MJPEG dari aplikasi kamera IP umumnya tidak terenkripsi secara default. Gunakan hanya pada jaringan WiFi lokal tepercaya.
- Jangan meneruskan (port forward) port stream kamera ke internet publik tanpa autentikasi tambahan, karena berisiko memberi akses video langsung kepada pihak tidak berwenang.
- Bila aplikasi kamera IP yang dipakai mendukung username dan password, aktifkan fitur tersebut saat digunakan di jaringan bersama.

## Potensi Pengembangan

- Panel konfigurasi berbasis file eksternal (YAML/JSON) untuk parameter tuning tanpa mengedit kode.
- Dukungan ekspor video pendek, bukan hanya foto diam.
- Kalibrasi ambang gestur otomatis (adaptive threshold) berdasarkan ukuran tangan pengguna.
- Filter lensa tambahan dan dukungan preset warna kustom untuk pena gambar.
- Opsi headless/tanpa GUI untuk logging otomatis pada perangkat edge.

## Kontribusi

Kontribusi dalam bentuk laporan isu, saran fitur, atau pull request dipersilakan. Sertakan deskripsi perubahan, langkah reproduksi bila melaporkan bug, dan pastikan kode baru mengikuti gaya penamaan variabel Bahasa Indonesia yang sudah konsisten di seluruh skrip.

## Lisensi

Proyek ini belum menyertakan berkas lisensi resmi. Untuk proyek open source personal atau edukatif, MIT License umum digunakan karena permisif dan sederhana. Tambahkan berkas `LICENSE` sesuai pilihan Anda sebelum merilis repository secara publik.