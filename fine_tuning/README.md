# Модуль тонкой настройки (Fine-Tuning) с использованием LoRA

Этот модуль содержит скрипт `train.py`, предназначенный для эффективного дообучения (fine-tuning) причинно-следственных языковых моделей (Causal LM) с помощью технологии LoRA (Low-Rank Adaptation). 

Скрипт оптимизирован для работы как на мощных GPU (включая современные карты RTX 40xx/50xx), так и в ограниченных окружениях (CPU).

---

## 🛠️ Основные возможности и оптимизации

1. **Динамическое определение целевых модулей (Target Modules)**:
   Скрипт автоматически распознает архитектуру модели (`GPT-2`, `LLaMA`, `Mistral`, `BLOOM`, `OPT`) и настраивает адаптеры LoRA на соответствующие слои (например, `c_attn`, `q_proj`, `v_proj`).
2. **Аппаратные оптимизации**:
   - **4-bit квантование (QLoRA)**: Автоматическая настройка `bitsandbytes` (Double Quantization, тип константы NF4) для экономии VRAM.
   - **Gradient Checkpointing**: Автоматически включается на видеокартах с объемом памяти менее 10 ГБ (или содержащих в имени `RTX 5060`) для предотвращения ошибок Out-Of-Memory (OOM).
   - **Интеллектуальный выбор оптимизаторов**: Использование `paged_adamw_8bit` при квантовании на GPU и стандартного `adamw_torch` в остальных случаях.
3. **Детальное логирование**:
   Кастомный callback `DetailedLoggingCallback` выводит в реальном времени прогресс в процентах, текущий Loss, Learning Rate и уровень потребления видеопамяти GPU на каждом шаге.
4. **Безопасный CPU Fallback**:
   Если CUDA недоступна, скрипт автоматически отключает квантование и переводит все вычисления на CPU без падения программы.

---

## 📋 Параметры запуска (`train.py`)

| Параметр | Тип | По умолчанию | Описание |
| :--- | :--- | :--- | :--- |
| `--model_name` | `str` | *Обязательный* | Имя базовой модели с Hugging Face (например, `ai-forever/rugpt3small_based_on_gpt2`). |
| `--dataset_path` | `str` | *Обязательный* | Путь к файлу датасета (`.json` или `.jsonl`). |
| `--output_dir` | `str` | `./lora_model` | Директория для сохранения обученных весов адаптера LoRA. |
| `--num_train_epochs` | `int` | `3` | Количество эпох обучения. |
| `--per_device_train_batch_size` | `int` | `4` | Размер батча на одно устройство. |
| `--gradient_accumulation_steps` | `int` | `4` | Количество шагов накопления градиента перед обновлением весов. |
| `--learning_rate` | `float` | `2e-4` | Начальная скорость обучения (Learning Rate). |
| `--max_length` | `int` | `512` | Максимальная длина токенизированной последовательности. |
| `--use_4bit` | `flag` | `False` | Флаг для включения 4-bit квантования (требует GPU с поддержкой CUDA). |
| `--device` | `str` | `auto` | Устройство для вычислений: `auto`, `cpu` или `cuda`. |
| `--lora_r` | `int` | `16` | Ранг матриц LoRA (Rank). |
| `--lora_alpha` | `int` | `32` | Параметр масштабирования LoRA (Alpha). |
| `--lora_dropout` | `float` | `0.05` | Вероятность dropout для слоев LoRA. |

---

## 🚀 Команды для запуска

> [!NOTE]
> При запуске скрипта из папки `fine_tuning`, пути к датасетам указываются относительно нее либо абсолютными путями.

### 1. Обучение на GPU с квантованием (Рекомендуется для больших моделей)
Идеально для видеокарт с объемом памяти от 6–8 ГБ:
```powershell
python .\fine_tuning\train.py --model_name "ai-forever/rugpt3small_based_on_gpt2" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\lora_model_gpu" --use_4bit --num_train_epochs 5 --device cuda
```

### 2. Обучение на CPU (Медленный режим для тестов)
Если у вас нет совместимого GPU, обучение можно провести на центральном процессоре:
```powershell
python .\fine_tuning\train.py --model_name "ai-forever/rugpt3small_based_on_gpt2" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\lora_model_cpu" --num_train_epochs 6 --per_device_train_batch_size 2 --gradient_accumulation_steps 2 --device cpu
```

### 3. Быстрый Smoke-test (Проверка кода)
Быстрый прогон на микро-модели `tiny-gpt2` для проверки отсутствия ошибок в коде:
```powershell
python .\fine_tuning\train.py --model_name "sshleifer/tiny-gpt2" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\tmp_test" --num_train_epochs 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --max_length 32 --device cpu
```

---

## ⚡ Особенности совместимости (RTX 5060 и Blackwell)

При обучении на картах архитектуры Blackwell (Compute Capability 12.0+) с использованием квантования (`bitsandbytes`) могут возникать предупреждения или ошибки несовместимости CUDA-ядер. 

**Решение**:
1. Установите nightly-сборку PyTorch:
   ```powershell
   pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu124
   ```
2. В случае неустранимых ошибок бинарных ядер `bitsandbytes`, отключите флаг `--use_4bit` и проводите обучение в режиме `fp16` на GPU или на `cpu`.
