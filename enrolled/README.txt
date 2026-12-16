FOLDER FOTO WAJAH DIKENAL (TIDAK DIHITUNG SEBAGAI CUSTOMER)
============================================================

Taruh foto wajah karyawan / pemilik / orang dalam di folder ini,
lalu klik dua kali enroll_faces.bat di folder utama.
Wajah yang tersimpan akan berlabel "DIKENAL: nama" di dashboard dan
TIDAK menambah hitungan customer.

ATURAN NAMA FILE
----------------
Nama file = nama orang. Beberapa foto per orang sangat dianjurkan
(3-5 foto, makin akurat) dengan akhiran nomor:

    Budi.jpg
    Budi_2.jpg
    Budi_3.jpg
    Sari Dewi.png
    Sari Dewi_2.png

Atau subfolder per orang:

    Budi\foto1.jpg
    Budi\foto2.jpg

Format yang didukung: .jpg .jpeg .png .bmp .webp

TIPS FOTO SUPAYA AKURAT
-----------------------
- Wajah menghadap kamera, terang, tidak buram, satu wajah per foto.
- Campur sudut dan jarak: lurus, sedikit miring kiri/kanan, dekat,
  dan sejauh jarak kamera CCTV ke pintu.
- Paling bagus: sertakan 1-2 potongan gambar dari kamera CCTV itu
  sendiri (screenshot saat orangnya lewat pintu).
- Bila orangnya kadang memakai topi/kacamata/masker, sertakan foto
  dengan dan tanpa aksesoris itu.

CARA LAIN: LEWAT DASHBOARD (v6)
-------------------------------
Foto karyawan juga bisa ditambah/dihapus dari dashboard web
(http://localhost:8080, bagian "Karyawan dikenal"): upload foto +
nama, hapus per foto (tombol x di thumbnail) atau per karyawan.
Foto upload tersimpan ke folder ini dengan penamaan yang sama dan
langsung berlaku tanpa restart.

MENGHAPUS ORANG
---------------
Dari dashboard: tombol "Hapus karyawan" (langsung berlaku).
Atau hapus foto-fotonya dari folder ini lalu jalankan lagi
enroll_faces.bat. Atau dari Command Prompt:
    enroll_faces.bat --remove "Budi"
(sekalian hapus fotonya, kalau tidak ia tersimpan lagi saat
enrollment berikutnya).

CATATAN
-------
- Mode customers (run_customers.bat) juga otomatis membaca folder
  ini saat start bila isinya berubah, jadi enroll manual sebenarnya
  opsional — tapi berguna untuk memeriksa foto mana yang berhasil
  terbaca wajahnya.
- File ini (README.txt) boleh dihapus, tidak berpengaruh.
