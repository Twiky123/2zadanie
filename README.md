# Распознавание поражений листьев

Все команды выполняются из папки 2zadanie. Распакованный исходный набор находится в data/images. Для переноса достаточно распаковать leaves.zip в data. Нужен Python 3.12.

```powershell
python -m pip install -r requirements.txt
python Distribution.py data/images
python Augmentation.py "data/images/Apple/Apple_scab/image (1).JPG" --out examples
python Transformation.py "data/images/Apple/Apple_scab/image (1).JPG" examples
python Transformation.py data/images/Apple/Apple_rust processed
python train.py data/images
python predict.py "data/images/Apple/Apple_scab/image (1).JPG"
```

Для одиночного изображения программы открывают окно просмотра. Для пакетной работы у Augmentation.py есть опция `--no-show`, у Transformation.py — `--no-show` и каталог назначения. Результаты не записываются поверх исходников.

Для демонстрации уже обученной модели нужны predict.py, vision.py и results/model.zip. Фотографию можно передать по любому пути. Метки содержат вид растения и состояние листа. Словарь: healthy — здоровый лист, Black_rot — чёрная гниль, scab — парша, rust — ржавчина, Esca — эска, spot — пятнистость.

train.py удаляет точные совпадения декодированных пикселей и делит оригиналы по классам с seed 42. Аугментация балансирует только обучающую часть. Внутри results/model.zip каталог augmented содержит фактически использованные копии, сгруппированные по классу. В results/features.csv для каждого файла указаны выборка, класс и вектор признаков. В results/results.json находятся все измеренные метрики, порядок классов, матрица ошибок и имена примеров. Для новой серии экспериментов используйте train.py с отдельным каталогом --out.


## Совместная работа

Ветка `main` содержит версию для сдачи, `dev` — общую версию в разработке. Для каждой задачи создавайте отдельную ветку от свежей `dev`, например `feature/leaf-mask`. Отправляйте изменения через pull request в `dev`. После проверки прогноза и материалов для защиты объединяйте `dev` с `main`.

Архив модели хранится в Git LFS. Для первой настройки выполните `git lfs install`, а для загрузки архива после клонирования — `git lfs pull`.
