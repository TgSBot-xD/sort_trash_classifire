
**Проект sort_trash_classifire**

*Описание*

Проект написан в исследовательских целях для обучения модели распознавания мусора. 
Проект больше сосредоточен на изучении слоёв модели CNN, чем на гиперпараметрах.

*Для установки выполнить*

Для установки выполните последовательно

```python
python -m venv venv
```

Далее для того, что бы зайти в изолированную оболочку python:
```powershell
.\venv\Scripts\Activate.ps1
```

```linux
source .venv/bin/activate
```

```pip
pip install -r reqirements.txt
```

*Для запуска*

```python
python ./main.py --mode [train, predict, test, transfer_learning] optional:[--test-train, --no-test-train. Default: --no-test-train]
```

--mode: отвечат за режим запуска
--test-train: отвечает за проверку тренировки модели на одном батче

Можно посмотреть через --help за параметрами

*Примечание*

Параметры тренировки модели находяться в configuration.py

Для запуска predict модели необходимо иметь в основной части проекта фото под название photo.jpt(или замените на свою)

**WARNING: динамическая смена фото через CLI не реализована.**

*DataSet*
Имеет смысл скачивать если вы хотите на основе этого создавать свою модель.

Что бы скачать DataSet:

```powershell
curl.exe -fL -o .\data\trashnet.zip "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
```

Альтернатива:

```powershell
curl -fL -o .\data\realwaste.zip
  "https://www.kaggle.com/api/v1/datasets/download/joebeachcapital/realwaste"
```

