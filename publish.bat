@echo off
echo ===================================================
echo  melek-memory PyPI Yayinlama Yardimcisi
echo ===================================================
echo.

echo [1/3] Python build ve twine kütüphaneleri kuruluyor/güncelleniyor...
python -m pip install --upgrade build twine

echo.
echo [2/3] Eski derleme dosyalari temizleniyor ve yeni sürüm derleniyor...
if exist dist (
    rmdir /s /q dist
)
if exist build (
    rmdir /s /q build
)
if exist melek_memory.egg-info (
    rmdir /s /q melek_memory.egg-info
)

python -m build

echo.
echo [3/3] PyPI'a yükleme baslatiliyor...
echo Not: Kullanici adi olarak '__token__' girin,
echo sifre olarak da PyPI'dan aldiginiz 'pypi-...' token degerini yapistirin.
echo.
python -m twine upload dist/*

echo.
echo Paket basariyla yayinlandi!
pause
