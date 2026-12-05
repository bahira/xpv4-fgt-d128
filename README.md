# XPv4 D=128 on a Fast Gauss Transform / RBF lifting

**A 127-d Gaussian KDE at D = 128**, with the XPv4 dual AABB/ball page
hierarchy and a brute-force FP32 oracle.

127-d inputs are lifted to 128 dims:

```
K_t = [ x_t , -0.5*||x_t||^2 ]
Q   = [ q   ,  1              ]
<Q,K_t> = <q,x_t> - 0.5*||x_t||^2 = -0.5*||x_t - q||^2 + 0.5*||q||^2
```

so the softmax over `t` is exactly the Gaussian kernel `exp(-0.5||x_t-q||^2)`
up to a constant. Keys are indexed into pages of 256 and chunks of 16, each
block storing the float box `[L,U]`, the centroid `mu` and the exact radius
`R = max_t ||K_t - mu||`. Pruning uses

```
UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
```

Both terms are provably `>= max_t <Q,K_t>` (Hölder for the box, Cauchy-Schwarz
for the ball). Pages below `m_best - DP` contribute through their mean, chunks
below `m_best - DC` through theirs, the rest are evaluated exactly.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

```
Build+index: 5320.6 ms (D=128=127+norm, N=1048576, sigma=0.050)
Brute force FP32: 316.6 ms  max=65.11642 arg=123456 (needle=123456)
XPv4: 2.5 ms | hits=1/1 (arg=123456) | cos=1.000000 | dlogZ=0.00000 | chunks 16/65536 (0.024%)
Bound check (UB >= true max): 0 violations over 69632 blocks
exit 0
```

- **argmax exact**: XPv4 returns the planted needle, same as the exhaustive scan.
- **Bound safety**: over all 4,096 pages and 65,536 chunks the bound never
  underestimates the true maximum (0 violations).
- **Pruning**: 0.024% of chunks opened (16 chunks, the needle's page).

## Honest limits

- The bounds are evaluated in exact FP32 real arithmetic. This is the XPv4
  *algebra* (dual bound + hierarchy), not the int8 quantized production kernel.
- `DP`/`DC` are heuristic pruning margins, not a fidelity guarantee. With the
  default data the needle dominates the softmax, so `cos = 1.0` and
  `dlogZ = 0.0` to 6 decimals do not stress the mean-fallback approximation;
  lower `DP`/`DC` or raise `SIGMA` to expose it.
- One synthetic dataset: page-clustered Gaussian points with a planted needle.
  It is not a claim about a real KDE corpus.
- D = 128 is where the ball radius grows; on unclustered random points the
  bounds barely prune. The points here are page-clustered, which is what makes
  the hierarchy useful.

## Build and run

Linux or WSL (POSIX):

```bash
gcc -O3 -march=native xp_fgt_d128.c -o xp_fgt_d128 -lm
./xp_fgt_d128                  # DP=10 DC=5 SIGMA=0.05
DP=2 DC=1 SIGMA=0.2 ./xp_fgt_d128   # tighter pruning, noisier pages
```

or `./run.sh` / `make run`.

## License

MIT.
