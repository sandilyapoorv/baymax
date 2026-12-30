UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
WARN := -Wall -Wextra -Werror -Wno-unused-parameter

ifeq ($(UNAME_S),Darwin)
CC ?= clang
STD := -std=c11
ARCH_FLAG := $(if $(filter arm64,$(UNAME_M)),-mcpu=native,-march=native)
REL_CFLAGS := $(STD) -O3 $(ARCH_FLAG) -fno-math-errno -fno-trapping-math -pthread $(WARN)
REL_LDFLAGS := -lm -pthread
DBG_CFLAGS := $(STD) -g -O1 $(ARCH_FLAG) -fno-omit-frame-pointer -pthread $(WARN)
DBG_LDFLAGS := -lm -pthread
ASAN_CFLAGS := $(STD) -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -pthread $(WARN)
ASAN_LDFLAGS := -lm -pthread -fsanitize=address,undefined
else
CC := gcc
STD := -std=c11 -D_GNU_SOURCE
REL_CFLAGS := $(STD) -O3 -march=native -fno-math-errno -fno-trapping-math -pthread -flto $(WARN)
REL_LDFLAGS := -lm -pthread -flto
DBG_CFLAGS := $(STD) -g -O1 -march=native -fno-omit-frame-pointer -pthread $(WARN)
DBG_LDFLAGS := -lm -pthread
ASAN_CFLAGS := $(STD) -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -pthread $(WARN)
ASAN_LDFLAGS := -lm -pthread -fsanitize=address,undefined
endif

TARGET := baymax_engine
TARGET_DBG := baymax_engine_dbg
SRCS := baymax_engine.c
HDRS := bxe_compat.h bxe_gpu.h bxe_gguf.h bxe_quants.h bxe_pool.h bxe_kv_q8.h bxe_gbnf.h bxe_head.h bxe_cache.h bxe_model.h bxe_server.h

ifeq ($(CUDA),1)
CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= native
NVCC := $(CUDA_HOME)/bin/nvcc
REL_CFLAGS += -DBXE_USE_CUDA
DBG_CFLAGS += -DBXE_USE_CUDA
EXTRA_OBJS += bxe_cuda.o
REL_LDFLAGS += -L$(CUDA_HOME)/lib64 -lcudart -lstdc++
DBG_LDFLAGS += -L$(CUDA_HOME)/lib64 -lcudart -lstdc++
bxe_cuda.o: bxe_cuda.cu bxe_gpu.h bxe_gguf.h
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -DBXE_USE_CUDA -c bxe_cuda.cu -o bxe_cuda.o
endif

ifeq ($(METAL),1)
REL_CFLAGS += -DBXE_USE_METAL
DBG_CFLAGS += -DBXE_USE_METAL
EXTRA_OBJS += bxe_metal.o
REL_LDFLAGS += -framework Metal -framework Foundation
DBG_LDFLAGS += -framework Metal -framework Foundation
bxe_metal.o: bxe_metal.m bxe_gpu.h bxe_gguf.h
	$(CC) -ObjC -O3 -DBXE_USE_METAL -c bxe_metal.m -o bxe_metal.o
endif

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS) $(EXTRA_OBJS)
	$(CC) $(REL_CFLAGS) $(SRCS) $(EXTRA_OBJS) -o $(TARGET) $(REL_LDFLAGS)

debug: $(TARGET_DBG)

$(TARGET_DBG): $(SRCS) $(HDRS) $(EXTRA_OBJS)
	$(CC) $(DBG_CFLAGS) $(SRCS) $(EXTRA_OBJS) -o $(TARGET_DBG) $(DBG_LDFLAGS)

asan: $(SRCS) $(HDRS)
	$(CC) $(ASAN_CFLAGS) $(SRCS) -o $(TARGET_DBG) $(ASAN_LDFLAGS)

clean:
	rm -f $(TARGET) $(TARGET_DBG) *.o *.d

.PHONY: all debug asan clean
