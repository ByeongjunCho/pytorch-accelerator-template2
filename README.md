# PyTorch + Hugging Face Accelerate + Hydra 연구용 템플릿

MNIST 분류와 Whisper Large V3 Turbo LoRA 음성 인식을 예제로 제공하는 연구용 템플릿입니다. 공통 학습 루프와 모델별 평가·생성 로직은 PyTorch로 작성되어 있습니다. Hugging Face Accelerate는 장치 배치, mixed precision, gradient accumulation과 분산 통신을 담당하고, Hydra는 설정 조합, CLI override, sweep과 실행 디렉터리를 관리합니다.

## 현재까지 적용한 내용

- Hugging Face Trainer 기반 실험을 직접 수정할 수 있는 PyTorch 학습 루프로 전환하고, MNIST와 Whisper가 공통 Trainer를 사용하도록 구성했습니다.
- Whisper는 학습 로더 하나와 검증 로더 두 개를 사용합니다. 로더별 loss, 생성 결과와 WER·CER을 기록하며 첫 번째 검증 로더를 모델 선택 기준으로 사용합니다.
- 모델별 실행 디렉터리, Hydra sweep의 작업별 프로세스와 저장 경로, W&B의 epoch·optimizer step 기록을 정리했습니다.
- LoRA 모델 가중치와 optimizer·scheduler·RNG·FP16 GradScaler 상태를 체크포인트에 저장합니다. 실행에 사용한 설정, 데이터 split, 라이브러리 버전과 모델 revision도 함께 기록합니다.

## 프로젝트 구조와 이름 규칙

```text
configs/
  train.yaml, eval.yaml                   # Hydra 진입 설정
  data/, model/, trainer/, logger/        # 구성 요소별 설정 그룹
  experiment/, paths/, hydra/             # 실험 조합, 경로, 실행 설정
src/
  train.py, eval.py                       # 학습과 독립 평가 진입점
  engine/
    _trainer.py                          # 공통 학습 루프
    whisper-large-v3-turbo/
      lora_trainer.py                     # Whisper LoRA 학습·평가·생성
  models/
    mnist_cnn/classifier.py
    whisper_large_v3_turbo/__init__.py    # Whisper와 LoRA 모델 구성
  data/, losses/, metrics/, optim/        # 데이터와 교체 가능한 구성 요소
  loggers/_base.py                        # 공통 로거 인터페이스
  utils/                                 # 설정, 체크포인트, 실행 기록
scripts/train_mnist.sh
scripts/train_whisper_lora.sh
notebooks/                               # 모델과 데이터 탐색
tests/
logs/                                    # 실행 산출물
```

| 대상 | 규칙 |
| --- | --- |
| 공통 기반 파일 | 이름 앞에 `_`를 붙입니다. 예를 들어 `src/engine/_trainer.py`, `src/loggers/_base.py`입니다. |
| 모델 코드 | 모델별로 `src/models/<모델 ID>/`에 둡니다. 예를 들어 MNIST 구현은 `src/models/mnist_cnn/classifier.py`, Whisper 모델 구성은 `src/models/whisper_large_v3_turbo/__init__.py`에 있습니다. Python 패키지명과 Hydra의 `model.name`에는 `snake_case`를 사용합니다. 모델 공통 코드는 `src/models/` 바로 아래에 둡니다. |
| 모델별 Trainer | `src/engine/<모델명>/trainer.py`에 두고 공통 `_trainer.py`를 상속합니다. Whisper 예제는 모델 디렉터리에 `whisper-large-v3-turbo`라는 원래 이름을 쓰며, LoRA 방식은 `lora_trainer.py`로 구분합니다. |
| Hydra 설정과 실행 스크립트 | 실험 설정은 `configs/experiment/<실험 ID>.yaml`, 학습 스크립트는 `scripts/train_<실험>.sh` 형태를 사용합니다. 예를 들어 `whisper_lora_test.yaml`은 `train_whisper_lora.sh`에서 선택합니다. |
| 실행 산출물 | `logs/<model.name>/<시각>-<실행명>/`에 둡니다. 실행명은 `paths.run_name`을 쓰고, 생략하면 `train` 또는 `eval`을 사용합니다. |

새 모델은 `src/models/__init__.py`의 registry와 `configs/model/`에 추가합니다. 모델별 Trainer 선택은 `src/engine/__init__.py`에서 처리합니다. optimizer와 scheduler는 `src/optim/`의 registry를 사용하며 Hydra의 `params`가 구현 함수에 전달됩니다.

## 설치

프로젝트 루트에서 실행합니다. PyTorch와 torchvision은 사용할 장치에 맞는 빌드를 설치합니다.

```bash
source /home/neoali_msi2/miniconda3/etc/profile.d/conda.sh
conda activate base
python -m pip install -r requirements.txt
```

## 학습과 평가

```bash
# CPU에서 train, validation, test를 각각 2배치로 제한해 확인
python -m src.train experiment=smoke

# 기본 MNIST 학습
python -m src.train

# 한 노드의 GPU 두 개로 학습
accelerate launch --multi_gpu --num_processes 2 -m src.train
```

MNIST 데이터는 기본적으로 `data/`에 다운로드됩니다. 기존 데이터가 있는 경우 `paths.data_dir=/absolute/path/to/data data.params.download=false`를 지정합니다. 예제의 validation과 test는 MNIST 공식 test split을 같이 사용합니다.

```bash
# 재개 예제의 첫 실행
python -m src.train experiment=smoke trainer.max_epochs=1

# 위 실행의 체크포인트부터 총 2 epoch까지 학습
python -m src.train experiment=smoke \
  'ckpt_path=logs/mnist_cnn/<first-run>/checkpoints/last.pt'

# 저장 가중치로 test split 독립 평가
python -m src.eval experiment=smoke \
  'ckpt_path=logs/mnist_cnn/<run>/checkpoints/last.pt'
```

`<first-run>`과 `<run>`에는 실제 `<시각>-<실행명>` 디렉터리 이름을 넣습니다. `ckpt_path`는 모델·optimizer·scheduler, epoch와 global step, 체크포인트 순위 및 early stopping 상태가 담긴 Accelerate 템플릿의 `.pt` 파일을 받습니다. 재개 결과는 새 실행 디렉터리에 기록됩니다. 새 체크포인트는 rank별 RNG와 FP16 GradScaler 상태도 복원합니다. 정확한 재개는 epoch 경계에서 동일한 데이터 분할, 설정과 world size를 사용하는 경우를 기준으로 하며, sampler는 seed와 epoch에서 순서를 다시 계산합니다. 이전 체크포인트는 저장돼 있던 상태만 복원합니다.

## Hydra 설정

`configs/train.yaml`과 `configs/eval.yaml`이 진입 설정입니다. `defaults`가 `data`, `model`, `trainer`, `logger`, `paths`, `hydra` 설정을 조합하고, `configs/experiment/`는 이 조합 위에 실험별 값을 적용합니다.

```bash
# 실행 전에 최종 설정 확인
python -m src.train experiment=smoke --cfg job --resolve

# 단일 실험에서 학습률, 평가·저장 주기 지정
python -m src.train optimizer.params.lr=0.0003 \
  trainer.validate_every_n_epochs=2 checkpoint.save_every_n_epochs=4

# 로컬 프로세스 하나에서 학습률 두 개를 각각 실행
python -m src.train -m experiment=smoke optimizer.params.lr=0.001,0.0003
```

| 설정 | 동작 |
| --- | --- |
| `trainer.cpu`, `trainer.mixed_precision` | CPU 강제 선택과 `no` / `fp16` / `bf16` 설정 |
| `trainer.gradient_accumulation_steps`, `trainer.max_grad_norm` | gradient 누적 및 clipping. clipping의 `null`은 비활성화 |
| `trainer.limit_train_batches`, `limit_val_batches`, `limit_test_batches` | 프로세스별 배치 수 상한. 양의 정수 또는 `(0, 1]`의 비율을 지정 |
| `trainer.validate_every_n_epochs`, `trainer.test_after_fit` | validation 주기 및 학습 후 test 실행 |
| `checkpoint.save_every_n_epochs` | 저장 주기. `null`이면 validation 주기를 따름 |
| `checkpoint.save_last`, `checkpoint.save_top_k` | `last.pt` 및 monitor 점수 상위 K개를 보존. 상위 K개에는 monitor가 기록된 epoch만 포함 |
| `early_stopping.monitor`, `mode`, `patience`, `min_delta` | 지표 기준 조기 종료. patience는 validation 횟수 |
| `scheduler.enabled`, `scheduler.interval` | 활성화 여부 및 `step` / `epoch` 단위 갱신 |

## 로그

로그 경로는 `logs/<모델명>/<시각>-<실행명>/`입니다. 모델명에는 Hydra의 `model.name`이 들어갑니다. `paths.run_name`을 지정하면 실행명으로 사용하고, 생략하면 스크립트명인 `train` 또는 `eval`을 사용합니다. 로그 루트는 `paths.log_dir`로 변경할 수 있습니다.

```bash
# 지정한 실행명으로 단일 실험 기록
bash scripts/train_whisper_lora.sh paths.run_name=cosine-baseline

# 같은 베이스 모델에서 학습률 sweep
python -m src.train -m experiment=whisper_smoke paths.run_name=lr-sweep \
  optimizer.params.lr=0.0001,0.0003
```

Sweep의 각 작업은 `<시각>-lr-sweep/0-optimizer.params.lr=0.0001/`처럼 작업 번호와 override를 붙인 하위 폴더에 기록됩니다. 폴더명에 쓰기 어려운 문자는 하이픈으로 바뀌며, 각 작업의 전체 설정은 `.hydra/overrides.yaml`에서 확인할 수 있습니다. 경로에 등호가 있는 체크포인트를 지정할 때는 `'ckpt_path="경로/checkpoints/last.pt"'`처럼 값까지 인용합니다. 각 sweep 작업은 별도 Python 프로세스에서 순차적으로 실행되므로 같은 sweep에서 precision을 바꿀 수 있습니다. W&B를 켜면 해당 실행 디렉터리의 `wandb/`에 기록됩니다.

| 파일 | 내용 |
| --- | --- |
| `.hydra/`, `config.yaml` | Hydra 원본 설정과 CLI override, 보간이 해석된 실행 설정 |
| `train.log` / `eval.log` | 모델 요약과 학습·평가 로그 |
| `metrics.csv`, `tensorboard/` | 기본 활성화된 metric 로그. CSV는 새 열이 생길 때만 기존 파일을 재작성합니다. |
| `runtime.json`, `data_manifest.jsonl` | 라이브러리 버전, 장치, 모델 revision과 실제 split별 샘플 ID |
| `checkpoints/last.pt`, `epoch=NNN-<지표>=<값>.pt` | 최신 체크포인트와 monitor 기준 상위 체크포인트 |
| `generation/epoch-NNN-loader-N.jsonl`, `generation/test.jsonl` | 검증 로더별 생성 결과와 최종 또는 독립 테스트 전사 |

지표와 체크포인트의 `epoch=NNN`은 0부터 시작합니다. 생성 파일의 `epoch-NNN`과 로더 번호는 1부터 시작합니다. step loss와 LR은 optimizer update 번호를 사용합니다.

```bash
tensorboard --logdir logs

# W&B를 로컬 오프라인 모드로 연결
python -m pip install '.[wandb]'
python -m src.train experiment=smoke logger.wandb.enabled=true logger.wandb.mode=offline
```

W&B는 기본 비활성화이며 온라인 실험은 `logger=wandb` 또는 `logger.wandb.enabled=true`로 명시적으로 켭니다. W&B 프로젝트와 run 정보는 `logger.wandb`에 설정합니다. 동일한 W&B run을 이어가려면 이전과 동일한 `id`와 적절한 `resume` 정책을 지정합니다.

W&B 라인 차트에서 X축을 `epoch`로 지정하고, Y축에 `epoch/generation/loader_1/wer`와 `epoch/generation/loader_2/wer`를 선택하면 검증 로더별 생성 WER을 비교할 수 있습니다. 학습 step 지표는 `global_step` 축을 사용합니다. 동일한 optimizer step에서 발생한 학습 step 지표와 epoch 지표도 각각 history 행에 저장됩니다.

## 테스트

```bash
python -m pip install '.[dev]'
python -m pytest -q
```

## Whisper Turbo + LoRA 예제

MNIST와 같은 Accelerate/Hydra 진입점에서 `openai/whisper-large-v3-turbo`의 LoRA를 학습합니다. 모델 생성 코드는 `src/models/whisper_large_v3_turbo/`에, 음성 전용 Trainer는 `src/engine/whisper-large-v3-turbo/lora_trainer.py`에 있습니다.

```bash
python -m pip install '.[whisper]'
python -m src.train experiment=whisper_smoke
bash scripts/train_whisper_lora.sh
python -m src.train experiment=whisper trainer.max_epochs=2 \
  trainer.generation.every_n_epochs=2 trainer.generation.batch_limit=0.25
```

`scripts/train_whisper_lora.sh`는 `experiment=whisper_lora_test`를 실행합니다. 기본값은 학습 10 epoch와 2 epoch마다 검증 로더별 최대 30배치 생성입니다. 각 로더가 30배치보다 짧으면 그 로더의 전체 배치를 사용합니다. 터미널의 tqdm 진행 막대에는 현재 epoch, 처리한 배치 수, loss, optimizer step과 LR이 표시됩니다.

`configs/experiment/whisper_lora_test.yaml`의 `optimizer.params`와 `scheduler.params`는 `src/optim/torch_optim.py`의 AdamW와 CosineAnnealingLR에 전달됩니다. `optimizer.params.lr`는 초기 학습률입니다. scheduler는 epoch마다 한 번 갱신되며 `scheduler.params.T_max`는 총 학습 epoch를 따르고 `eta_min`은 최저 학습률을 정합니다. 스크립트에 `optimizer.params.lr=0.0002 scheduler.params.eta_min=0.000002`처럼 override를 덧붙일 수 있습니다.

모델은 Hugging Face의 로컬 캐시에서 읽습니다. 기본 데이터 캐시 경로는 `$HOME/.cache/huggingface/datasets`이며 `data.params.cache_dir`로 변경할 수 있습니다. 현재 서버의 LibriSpeech dummy 캐시는 한 화자의 영어 음성 73개를 담고 있습니다. 세 챕터를 학습 33개, 검증 25개, 테스트 15개로 나눕니다. 검증 챕터는 13개와 12개의 서로 겹치지 않는 두 로더로 나눠 입력 순서대로 평가합니다. 이 샘플은 전체 LibriSpeech의 성능을 평가하는 용도보다는 학습 경로를 확인하는 데 적합합니다.

| 설정 | 동작 |
| --- | --- |
| `trainer.generation.every_n_epochs` | N번째 epoch마다 validation split에서 생성. `0`은 학습 중 생성을 끕니다. |
| `trainer.generation.batch_limit` | `-1`은 전체, 양의 정수는 배치 개수, `0.0 < x <= 1.0`인 소수는 배치 비율을 올림한 개수, `0`은 생성 생략 |
| `trainer.generation.max_new_tokens`, `num_beams` | 생성 토큰 한도와 beam 수 |

생성 결과는 실행 디렉터리의 `generation/epoch-001-loader-1.jsonl`, `epoch-001-loader-2.jsonl`에 로더별로 저장하며 각 행에 음성 ID, 원문, 전사가 들어갑니다. 파일명의 epoch는 1부터 시작합니다. 검증 loss와 생성 WER은 `val/loader_1/loss`, `generation/loader_1/wer`처럼 로더 번호가 포함된 키로 기록됩니다. 기존 `val/loss`와 `generation/wer`는 첫 번째 로더 값으로 유지되며, 체크포인트 선택과 조기 종료의 기본 기준은 첫 번째 로더의 `val/loss`입니다. 두 번째 이후 로더의 지표는 비교용이며 모델 선택에는 사용하지 않습니다. 영어 정규화 후 전체 참조 단어·문자 수를 분모로 하는 micro WER·CER과 치환·삭제·삽입 비율을 CSV, TensorBoard 및 실행 로그에 기록합니다. W&B를 활성화한 경우 같은 지표가 전달됩니다. `generation/wer`와 `generation/cer`는 퍼센트로 환산하기 전의 비율 값입니다.

체크포인트의 `model_state_dict`에는 PEFT LoRA 가중치만 들어 있습니다. 재개에 필요한 LoRA optimizer·scheduler 및 epoch 상태도 함께 저장합니다. 재개 및 독립 평가에는 같은 베이스 모델과 LoRA 설정을 사용합니다.

```bash
python -m src.train experiment=whisper_smoke trainer.max_epochs=2 \
  'ckpt_path=logs/whisper_large_v3_turbo/<시각>-train/checkpoints/last.pt'
python -m src.eval experiment=whisper_smoke \
  'ckpt_path=logs/whisper_large_v3_turbo/<시각>-train/checkpoints/last.pt'
```

### 화자 분리 데이터와 정밀도 검증

LibriSpeech 전체 실험에는 `data.params.split_files`로 로컬 Arrow 파일 또는 split별 Parquet shard 목록을 지정합니다. `train`, `validation_1`, `test`가 필수이고 `validation_2`를 추가할 수 있습니다. 코드가 split 간 중복 음성 ID와 학습·검증·테스트 간 화자 겹침을 검사합니다. 재실행에는 같은 파일 목록을 사용하며, 실행별 `data_manifest.jsonl`에서 실제 샘플 ID와 화자·챕터를 확인할 수 있습니다.

```bash
python -m src.train experiment=whisper \
  'data.params.split_files={train:/data/train.parquet,validation_1:/data/dev-clean.parquet,validation_2:/data/dev-other.parquet,test:/data/test.parquet}'

# 단일 GPU에서 BF16과 FP16을 각각 별도 프로세스로 smoke 검증
python -m src.train -m experiment=whisper_smoke,whisper_fp16_smoke \
  trainer.limit_train_batches=4 paths.run_name=precision-smoke
```

`whisper_smoke`는 BF16을, `whisper_fp16_smoke`는 FP16과 초기 GradScaler scale `8192`를 사용합니다. 기본 Whisper 모델 revision은 서버에서 검증한 모델 스냅샷으로 고정돼 있습니다.

## 확인한 실행 결과

| 검증 | 결과 |
| --- | --- |
| 자동 테스트 | 24개 통과 |
| MNIST | CPU 단일 실행과 독립 평가, CPU 2-rank 분산 실행을 확인했습니다. 결정론 모드의 2 epoch 실험에서는 중간 체크포인트에서 재개한 최종 가중치가 연속 학습 결과와 일치했습니다. |
| Whisper 다중 검증 | 10 epoch 실행에서 2·4·6·8·10번째 epoch의 생성 지표가 두 검증 로더에 대해 각각 CSV·JSONL과 로컬 W&B history에 기록됐습니다. [실행 지표](logs/whisper_large_v3_turbo/2026-12-03_17-36-32_595294-multi-val-wandb/metrics.csv) |
| GB10 BF16·FP16 | 실측 장치는 NVIDIA GB10, compute capability 12.1입니다. 두 모드 모두 단일 GPU에서 Whisper optimizer update 4회, 검증 생성 및 체크포인트 저장을 완료했습니다. FP16에서 GradScaler 복원과 추가 optimizer update도 확인했습니다. [정밀도 스모크 결과](logs/whisper_large_v3_turbo/2026-12-03_18-03-29_191312-precision-smoke-verified/) |

검증에 사용한 PyTorch 빌드는 GB10에서 지원 capability 상한을 12.0으로 표시하는 경고를 출력했습니다. 위 BF16·FP16 실행은 완료됐습니다. 멀티 GPU와 화자가 분리된 전체 LibriSpeech 학습은 이 서버에서 검증 범위에 포함하지 않았습니다.
