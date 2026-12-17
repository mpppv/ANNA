# Software build settings for this project (tracked in git so that a fresh
# clone builds the BERT inference with `make prog && make run`).
MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
TARGET_PREFIX := riscv64-unknown-elf
USE_SOFTWARE_CFU := 0
