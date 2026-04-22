CC      = gcc
CFLAGS  = -Wall -Wextra
LDFLAGS =

# ── Build mode ──────────────────────────────────────────────
DEBUG ?= 0
ifeq ($(DEBUG), 1)
    CFLAGS += -g -O0
else
    CFLAGS += -O3
endif

# ── OpenMP (per-OS) ────────────────────────────────────────
UNAME := $(shell uname)
ifeq ($(UNAME), Linux)
    CFLAGS  += -fopenmp
    LDFLAGS += -lm -fopenmp
endif
ifeq ($(UNAME), Darwin)
    # Allow LIBOMP to be overridden from the environment; otherwise auto-detect via brew.
    LIBOMP  ?= $(shell brew --prefix libomp 2>/dev/null)
    CFLAGS  += -Xpreprocessor -fopenmp -I$(LIBOMP)/include
    LDFLAGS += -L$(LIBOMP)/lib -lomp -lm
endif

# ── Sources ────────────────────────────────────────────────
# Core library sources used by the model (and most tests)
LIB_SRC = src/gguf.c        \
          src/dequantize.c  \
          src/tokenizer.c   \
          src/ops.c         \
          src/utils.c       \
          src/model.c       \
          src/sampler.c     \
          src/chat.c

SRC     = main.c $(LIB_SRC)

# ── Run-time defaults ─────────────────────────────────────
MODEL      ?= LFM2.5-1.2B-Instruct-Q8_0.gguf
TEMP       ?= 0.8
TOP_P      ?= 0.9
MAX_TOKENS ?= 256

# ── Build directory ───────────────────────────────────────
BUILD_DIR  = build
TARGET     = $(BUILD_DIR)/llama

# ── Top-level binary ──────────────────────────────────────
$(TARGET): $(SRC) | mkdir_build
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) $(MODEL) $(TEMP) $(TOP_P) $(MAX_TOKENS)

# ── Tests ─────────────────────────────────────────────────
tests_load_gguf: tests/tests_load_gguf.c src/gguf.c | mkdir_build
	$(CC) $(CFLAGS) -o $(BUILD_DIR)/tests_load_gguf tests/tests_load_gguf.c src/gguf.c $(LDFLAGS)
	./$(BUILD_DIR)/tests_load_gguf $(MODEL)

tests_tokenizer: tests/tests_tokenizer.c src/tokenizer.c src/gguf.c | mkdir_build
	$(CC) $(CFLAGS) -o $(BUILD_DIR)/tests_tokenizer tests/tests_tokenizer.c src/tokenizer.c src/gguf.c $(LDFLAGS)
	./$(BUILD_DIR)/tests_tokenizer $(MODEL)

tests_model: tests/tests_model.c $(LIB_SRC) | mkdir_build
	$(CC) $(CFLAGS) -o $(BUILD_DIR)/tests_model tests/tests_model.c $(LIB_SRC) $(LDFLAGS)
	./$(BUILD_DIR)/tests_model $(MODEL)

tests: tests_load_gguf tests_tokenizer tests_model

# ── Housekeeping ──────────────────────────────────────────
mkdir_build:
	@mkdir -p $(BUILD_DIR)

clean:
	rm -rf $(BUILD_DIR)

.PHONY: run clean tests tests_load_gguf tests_tokenizer tests_model mkdir_build
