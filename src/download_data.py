# Download ETTh1 and Weather into data/.
# If a host is blocked on your network, download the file in the browser and put it in data/ by hand.
import os
import urllib.request

base = 'https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/'
files = {
    'ETTh1.csv': 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv',
    'weather.csv': base + 'weather/weather.csv',
}

os.makedirs('data', exist_ok=True)
for name, url in files.items():
    path = os.path.join('data', name)
    if os.path.exists(path):
        print(name, 'already there')
        continue
    print('downloading', name)
    try:
        urllib.request.urlretrieve(url, path)
        print('  size', round(os.path.getsize(path) / 1e6, 2), 'MB')
    except Exception as e:
        print('  failed:', e, '-> download it by hand from', url)
