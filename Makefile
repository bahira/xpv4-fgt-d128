CC      ?= gcc
CFLAGS  ?= -O3 -march=native -Wall -Wextra
LDLIBS  ?= -lm

xp_fgt_d128: xp_fgt_d128.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

run: xp_fgt_d128
	./xp_fgt_d128

clean:
	rm -f xp_fgt_d128 xp_fgt_d128.exe

.PHONY: run clean
