# NemoChonk-Nano-95B-A7B on Radiance

This branch adds [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (architecture `mistrallarge5`) to Radiance 2.10.1. The converted container and the draft files are at [gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance](https://huggingface.co/gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance).

What the branch adds, in `arch/mistrallarge5` and the kernel libraries:
- **The model:** GDP linear attention, sparse MQA with the lightning indexer, the latent MoE (MXFP4 routed experts, BF16 everything else, nothing re-quantised), the wide residual, the Pixtral vision tower, tool calls, and Mistral-native conversion (`rad-convert`).
- **Tensor parallelism:** TP1, TP2 and TP4 over the exact wire, with the shared expert and the dense FFN split across ranks and the latent and shared-expert reductions merged into one collective (`all_reduce2`).
- **MTP speculative decoding:** coupled drafting with adaptive depth (`--draft-coupling on --draft-depth adaptive`), a frequency-ranked draft vocabulary (plugin option `draft-vocab`), and an int8 draft head from a weight sidecar (`--weight-sidecar`). Verification always uses the trunk's BF16 head, so output is unchanged.
- **Decode launches:** chained, with fused wide-residual junctions.

## Serving

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
export RADIANCE_PLUGIN_OPTIONS="{ mistrallarge5: { draft-vocab: /path/to/draft-vocab.txt } }"
build/bin/radiance --model nemochonk-nano-95b-a7b-preview-native.rad \
  --weight-sidecar draft-sidecar.rad --served-model-name nemochonk-nano-95b-a7b \
  --tp 2 --tp-wire exact --kv-cache-dtype fp8 \
  --placement expert_tiered --vision-tower-placement ram --host-pool-mib 24000 \
  --max-num-seqs 4 --max-model-len 262144 --max-num-batched-tokens 4096 --prefill-span 8 \
  --prefix-cache-mib 4096 --prefix-resume nearest --checkpoint-policy tip-only --checkpoint-slots 16 \
  --num-speculative-tokens 4 --draft-coupling on --draft-depth adaptive
```

`--kv-cache-dtype fp8` is the checkpoint's own KV format. Use `--tp 4` on four cards (the whole model fits in VRAM) or drop `--tp` for one card with a larger `--host-pool-mib`.

## Benchmarks

Measured 2026-12-18 on AMD Radeon AI PRO R9700 cards (32 GiB, `gfx1201`, peer-to-peer through a PCIe switch), Radiance [`feat/nemochonk`](https://github.com/constantix/radiance-nemochonk).

Benchmark settings (the same for every TP size, as the benchmark recorded them):
- **Corpus:** v1.0, 5 passes per category, temperature 1.0, cold prefix cache (a nonce per request), 65,536-token context.
- **Engine:** `--tp-wire exact`, `--placement expert_tiered`, `--vision-tower-placement ram`, `--host-pool-mib 24000`, `--max-num-seqs 4`, `--max-num-batched-tokens 4096`, `--prefill-span 8`, `--prefix-cache-mib 4096`, `--prefix-resume nearest`, `--checkpoint-policy tip-only`, `--checkpoint-slots 16`.
- **Speculative decoding:** `--num-speculative-tokens 4 --draft-coupling on --draft-depth adaptive`, with the draft vocabulary and the int8 draft head below.

| | TP1 | TP2 | TP4 |
|---|---:|---:|---:|
| Combined decode, single stream (tok/s, weighted across categories) | 77.2 | 150.2 | 214.7 |
| Total throughput at 4 concurrent requests (tok/s) | 92.7 | 330.1 | 485.0 |
| Prefill at 64,000 tokens (tok/s, median) | 3,222 | 6,032 | 7,797 |
| Time to first token, p50 (ms, single stream) | 374 | 73 | 54 |
| Gap between stream updates, p99 (ms) | 45.2 | 19.0 | 13.2 |
| Requests succeeded at 4 concurrent | 48 / 48 | 48 / 48 | 48 / 48 |

TP1's total throughput peaked at 94.6 tok/s with 2 concurrent requests; TP2 and TP4 peaked at 4.

Median single-stream decode by category (tok/s):

| Category | TP1 | TP2 | TP4 |
|---|---:|---:|---:|
| json | 85.2 | 172.0 | 254.5 |
| file edit | 87.3 | 163.6 | 239.1 |
| math | 84.7 | 158.2 | 237.5 |
| summarization | 79.9 | 163.2 | 227.8 |
| code | 77.9 | 153.5 | 208.9 |
| reasoning | 69.8 | 142.9 | 210.0 |
| chat | 67.0 | 137.8 | 189.1 |
| prose | 68.9 | 114.1 | 167.8 |

Speculative decoding is lossless: the trunk verifies every drafted token with its own BF16 head, so greedy output is token-identical to `--num-speculative-tokens 0` (checked at TP1, TP2 and TP4).

## TP4 IQ8R-Head Container, Width-Split MoE & Flash 422B

For four-card `placement: all_vram` deployments (4x R9700, 128 GiB VRAM), `data/recipes/nemochonk-nano-iq8r-head-tp4.recipe` quantises the trunk and MTP block linears to rotated `IQ8R` (`w8a8` `fwht128`), uses rotated `group=128` on `*blk.*.gdp_out.weight` so `K / 4 = 384` divides cleanly at TP4 alongside TP1 and TP2, and quantises `output.weight` to `int8` (`group=128`), keeping the 512 native MXFP4 routed experts and Pixtral tower untouched (`54.93 GiB`, published with `nemochonk-draft-vocab.txt` at [Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD); `0.004457` nats median KLD, `94.25%` top-1 agreement vs the BF16-trunk container over 539 held-out positions).

Additional TP4 options and Flash 422B support:
- **Width-split routed experts (`expert-split=width|auto|ep`, default `auto` on quantised trunks):** slices all 512 experts across ranks along `expert_ff` (`1,024` columns/rank on Nano, parity-balanced 512-aligned `2,048 / 1,536` columns/rank on Flash `IQ3R-S`), removing `EP4` single-token rank skew (`+38.8%` decode and `+22.0%` prefill over `ep` on Flash 422B).
- **4-rank fused `IQ8R` junctions & sharded `fc2` / `eh_proj`:** 4-rank `ar_wres_write_read_rmsnorm` and `ar_wres_write_read_rmsnorm_had_quant_i8g`, fused `relu2_clamped_had_quant_i8g`, column-sharded `ffn_latent_out` folded into the junction collective (or `all_reduce2` when `fc2` is unsharded BF16), and row-sharded MTP `eh_proj` (`all_gather`).
- **Single-queue default on multi-rank `gfx1201` (`shortcut-overlap=auto|on|off`, `weight-prefetch=auto|on|off`, both default off under `auto`):** opening a second hardware AQL queue (`lane1`) on multi-rank `gfx1201` triggers RDNA4 MES multi-queue scheduling stalls (cutting Flash 422B `expert_tiered` decode from `138.4` to `59.2 tok/s` and causing intermittent `-34%` slow boots on Nano 95B `all_vram`). Both options remain available for explicit opt-in testing.
- **NemoChonk-Flash-422B-A24B-Preview:** `gdp.decay.lower_bound` (`-20.0`), `moe.router_bias_space = "logit"` (`sigmoid_logit`), runtime `5632 / 32 / 8` SDSA geometry, sequential Flash MTP (`mtp.shortcut_moe = false`), `RADIANCE_CALIB_ROWS_EXPERT` MXFP4 Hessian capture, and `IQ3R-S` trellis experts (`data/recipes/nemochonk-flash-iq3r-s.recipe`, published at [Pearcenator/NemoChonk-Flash-422B-IQ3R-S-RAD](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-S-RAD): `176.27 GiB`, `0.009472` nats median KLD vs the native MXFP4 Tier-0 oracle, `300 / 300` bit-identical TP4 greedy determinism).

Ready-to-run YAML server presets validated with `radiance --check` are included under `configs/`:
- [`configs/nemochonk-nano-tp4-allvram.yaml`](../configs/nemochonk-nano-tp4-allvram.yaml) (4x 32 GB VRAM, `all_vram`, `131K` ctx, `spec=4`)
- [`configs/nemochonk-nano-tp2-128gib.yaml`](../configs/nemochonk-nano-tp2-128gib.yaml) (2x 32 GB VRAM + 128 GiB RAM, `expert_tiered`, `262K` ctx, `spec=4`)
- [`configs/nemochonk-flash-tp4-256gib.yaml`](../configs/nemochonk-flash-tp4-256gib.yaml) (4x 32 GB VRAM + 256 GiB RAM, `262K` ctx, `16` seqs, `spec=3`)
- [`configs/nemochonk-flash-tp4-1m-8lane-256gib.yaml`](../configs/nemochonk-flash-tp4-1m-8lane-256gib.yaml) (4x 32 GB VRAM + 256 GiB RAM, `1M` ctx, `8` concurrent lanes via `--kv-streaming on`, `spec=3`)
- [`configs/nemochonk-flash-tp4-128gib.yaml`](../configs/nemochonk-flash-tp4-128gib.yaml) (4x 32 GB VRAM + 128 GiB RAM, `131K` ctx, `8` seqs, `spec=3`)

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
export RADIANCE_PLUGIN_OPTIONS="{ mistrallarge5: { draft-vocab: /path/to/nemochonk-draft-vocab.txt, expert-split: width, shortcut-overlap: off, weight-prefetch: off } }"
build/bin/radiance --model nemochonk-nano-iq8r-head-tp4.rad \
  --tp 4 --tp-wire exact --kv-cache-dtype fp8 \
  --placement all_vram --embedding-placement vram \
  --max-num-seqs 16 --max-model-len 131072 --max-num-batched-tokens 8192 \
  --prefill-span 4 --prefill-span-first on --prefill-span-min 0 \
  --num-speculative-tokens 4 --draft-coupling on --draft-verify traversal \
  --draft-depth adaptive --draft-depth-load on --draft-depth-load-from 2 \
  --weight-prefetch off --reasoning-effort high --reasoning-effort-map medium=high,auto=high,xhigh=max
```

Measured 2026-12-18/19 on 4x AMD Radeon AI PRO R9700 (32 GiB, `gfx1201`, 210 W cap / `-70 mV`, BetterBench 0.6.1 corpus v1.0, 5 passes/category, temperature 1.0, cold prefix cache; Nano `spec=4`, Flash `spec=3`):

| Metric (4x R9700 TP4 @ 210 W, `tp-wire: exact`) | Nano 95B `IQ8R-Head` (`54.93 GiB`, `all_vram`) | Flash 422B `IQ3R-S` (`176.27 GiB`, `expert_tiered`) |
|---|---:|---:|
| Combined decode, single stream (tok/s, weighted median) | **319.2** | **138.4** |
| Category medians: `math` / `json` / `file edit` / `summarization` | **352.8** / **359.0** / **353.5** / **362.2** | **163.6** / **154.1** / **153.4** / **149.1** |
| Category medians: `code` / `reasoning` / `chat` / `prose` | **325.1** / **293.8** / **291.6** / **249.7** | **139.3** / **127.3** / **123.2** / **118.8** |
| Total throughput at `c1` / `c4` / `c8` / `c16` (32/32 OK each) | **294.9** / **694.8** / **861.8** / **998.7** (`938.5` / `1,059.8` @ `spec=3`) | **118.0** / **193.2** / **221.8** / **218.7** |
| Cold prefill at `8K` / `16K` / `32K` / `64K` (tok/s, median) | **9,924** / **10,011** / **9,848** / **9,279** | **3,112** / **3,097** / **3,174** / **3,405** |
| Time to first token, p50 / gap between stream updates, p99 | **41 ms** / **9.1 ms** | **127 ms** / **22.1 ms** |
