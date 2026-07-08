# Fine-Tuning LLM c LoRA: Реабилитация пугливых собак (Tone of Voice: Кинолог-эксперт)

Проект по тонкой настройке (fine-tuning) языковой модели с использованием адаптеров LoRA (Low-Rank Adaptation). Модель обучается специфическому стилю общения (Tone of Voice) профессионального кинолога-реабилитолога пугливых собак (на примере эстонских гончих).

---

## 🎯 Описание Tone of Voice (Роль модели)
Модель выступает в роли **профессионального, заботливого, но строгого ИИ-кинолога**.
* **Стиль общения**: Лаконичный, научный, экспертный. Без сюсюканья, водных фраз и вводных клише («Отличный вопрос!», «Рад помочь»).
* **Теоретическая база**: Сигналы примирения (Calming Signals), теория стресса (шкала классической кинетики собак, концепция trigger stacking), физиологические показатели (ЧДД, мышечный тонус, положение ушей и хвоста, мидриаз).
* **Специфика породы**: Учитываются особенности эстонских гончих (высокая чувствительность к давлению/наказаниям, сильная связь с обонянием, реакция замирания (Freeze) или бегства (Flight) при испуге).

---

## 📂 Структура репозитория

```text
.
├── fine_tuning/
│   ├── train.py                  # Исходный скрипт обучения в модуле
│   └── README.md                 # Документация модуля обучения
├── inference/
│   ├── chat.py                   # Скрипт интерактивного тестирования модели (инференс)
│   └── README.md                 # Документация инференса
├── example_dataset.json          # Обучающий датасет (85 структурированных пар instruction/output)
├── train_russian_lora.py         # Корневой скрипт для быстрого локального запуска обучения
├── requirements.txt              # Список зависимостей
└── README.md                     # Документация всего проекта (этот файл)
```

---

## ⚙️ Системные требования и установка

### 1. Подготовка окружения (venv)
Рекомендуется использовать Python 3.11+.

```powershell
# Обновление pip и установка базовых зависимостей
python -m pip install --upgrade pip
python -m pip install -r .\requirements.txt
```

### 2. Поддержка CUDA (для видеокарт RTX, включая RTX 5060)
Для обучения на GPU с CUDA 12.8 выполните установку PyTorch:
```powershell
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

> [!IMPORTANT]
> **Специфика RTX 5060 (Blackwell, Compute Capability 12.0):**
> Данная архитектура требует PyTorch 2.5+ или nightly-сборок. Если при квантовании (`--use_4bit`) с библиотекой `bitsandbytes` возникают ошибки несовместимости ядер, используйте nightly-сборку PyTorch и запустите обучение без квантования (см. команды ниже).
> ```powershell
> python -m pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu124
> ```

### 3. Проверка доступности GPU
```powershell
python -c "import torch; print('Версия PyTorch:', torch.__version__); print('CUDA доступна:', torch.cuda.is_available())"
```

---

## 📊 Описание датасета (`example_dataset.json`)
Датасет полностью переписан и содержит **85 высококачественных пар** в формате JSON:
* `instruction` — типичный запрос владельца пугливой собаки (страх звуков, чужих людей, лифтов, натяжение поводка, проявление агрессии страха).
* `output` — детальный разбор ситуации экспертом с четким пошаговым протоколом действий и обоснованием через кинетику и физиологию стресса.

Пример структуры данных:
```json
{
  "instruction": "Эстонская гончая дрожит при звуке грозы и прячется под ванну. Как действовать?",
  "output": "Дрожь и поиск укрытия указывают на острую фазу стресса (дистресс). План действий: 1. Не извлекать собаку насильно. Укрытие под ванной снижает сенсорную перегрузку. 2. Завесить окна, включить белый шум... 3. Использовать сигналы примирения... 4. После грозы начать протокол систематической десенсибилизации..."
}
```

---

## 🚀 Запуск обучения (Fine-Tuning)

Скрипт `train_russian_lora.py` адаптирован для запуска из корня проекта. Все пути к датасету по умолчанию настроены на `example_dataset.json`.

### Вариант 1. Проверочный запуск (Smoke-test на CPU с tiny-моделью)
Для проверки работоспособности кода без скачивания тяжелых весов и без требований к GPU:
```powershell
python .\train_russian_lora.py --model_name "sshleifer/tiny-gpt2" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\tmp_cpu_test" --num_train_epochs 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --max_length 32 --device cpu
```

### Вариант 2. Быстрый старт на CPU (без GPU)
Используется модель `microsoft/DialoGPT-small`:
```powershell
python .\train_russian_lora.py --model_name "microsoft/DialoGPT-small" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\lora_model_cpu" --num_train_epochs 3 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --device cpu
```

### Вариант 3. Обучение на GPU с квантованием (4-bit LoRA)
Оптимально для экономии видеопамяти:
```powershell
python .\train_russian_lora.py --model_name "microsoft/DialoGPT-small" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\lora_model_gpu" --use_4bit --num_train_epochs 3 --device cuda
```

---

## 💬 Тестирование обученной модели (Инференс)

После завершения процесса обучения вы можете запустить интерактивный чат в терминале для проверки полученного Tone of Voice:

```powershell
# Для модели, обученной на CPU
python .\inference\chat.py --base_model "microsoft/DialoGPT-small" --lora_model ".\fine_tuning\lora_model_cpu"

# Для модели, обученной на GPU
python .\inference\chat.py --base_model "microsoft/DialoGPT-small" --lora_model ".\fine_tuning\lora_model_gpu"
```

При общении с моделью используйте вопросы из области собачьего поведения, чтобы оценить усвоенную терминологию и строгий тон эксперта.
