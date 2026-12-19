PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: verify test clean

verify:
	$(PYTHON) verify_all.py

test: verify

clean:
	rm -f 04-lazarus-crc/join.so \
	      02-pte-tuning/libpte_mmu.so \
	      02-pte-tuning/pte_mmu_demo \
	      02-pte-tuning/cuda_vmm_probe \
	      01-silicon-bframe/nvdec_nn_runner \
	      01-silicon-bframe/mac_vt_verify \
	      01-silicon-bframe/denoised.png \
	      01-silicon-bframe/demo_full.h264
