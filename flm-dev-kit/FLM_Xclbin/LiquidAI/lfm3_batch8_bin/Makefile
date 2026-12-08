# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
MODEL_TYPE ?= LFM3_1_7B
include makefiles/common.mk
include makefiles/kernel.mk
include makefiles/bitstream.mk

.PHONY: all kernel bitstream clean_all
all: bitstream
kernel: ${KERNEL_OBJS}
bitstream: ${XCLBIN_TARGETS}
clean_all:
	-@rm -rf build
