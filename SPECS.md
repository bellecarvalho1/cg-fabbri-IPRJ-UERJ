# Especificações de Hardware (CPU e GPU)

Documento gerado com base nas informações coletadas diretamente do sistema Linux e especificações oficiais da APU **AMD Ryzen 5 4600G**.

---

## GPU

- **Tipo:** GPU integrada (APU) — sem GPU dedicada NVIDIA (`nvidia-smi` não disponível)
- **Processador / APU:** AMD Ryzen 5 4600G with Radeon Graphics
- **Modelo (`lspci`):** AMD/ATI Renoir `[Radeon RX Vega 6 (Ryzen 4000/5000 Mobile Series)]` (`1002:1636`, rev `c9`)
- **Identificação real via KFD (`/sys/class/kfd/kfd/topology/nodes/1/properties`):** **Radeon Vega 7** (`gfx_target_version 90012` / arquitetura Vega GCN 5, `28` SIMDs, `4` SIMDs por CU = **7 Compute Units** ativos, `max_engine_clk_fcompute = 1900` MHz; o `lspci` exibe o rótulo genérico Vega 6 porque o PCI ID `1002:1636` é compartilhado na família Renoir)
- **Controlador de áudio associado (`lspci`):** AMD/ATI Renoir Radeon High Definition Audio Controller (`1002:1637`)
- **Driver de kernel em uso:** `amdgpu`
- **VBIOS:** `113-RENOIR-031`
- **Link PCIe interno:** `8.0 GT/s`, largura `x16` (PCIe 3.0 x16)
- **Clocks do núcleo gráfico (`pp_dpm_sclk`):** `200 MHz`, `400 MHz` (em repouso no momento da consulta) até `1900 MHz` (`1,9 GHz`)

### VRAM e Memória Compartilhada
- **VRAM dedicada / reservada (`mem_info_vram_total`):** **512 MiB** (`536.870.912` bytes) — ~**411,7 MiB** (`431.710.208` bytes) em uso no momento da consulta
- **Memória compartilhada dinâmica via GTT (`mem_info_gtt_total`):** ~**3,57 GiB** (`3.835.318.272` bytes)
- **Velocidade da VRAM:** Por ser uma GPU integrada sem memória GDDR dedicada, a VRAM utiliza diretamente a RAM do sistema, operando na mesma velocidade: **1600 MHz / 3200 MT/s (DDR4-3200)**
- **Largura de banda da VRAM (em Gb/s e GB/s):**
  - **Reportado pelo KFD (`/sys/class/kfd/kfd/topology/nodes/1/mem_banks/0/properties`):** `width 128` e `mem_clk_max 1600` (`1600 MHz` = `3200 MT/s` DDR4)
  - **Dual-Channel (128 bits — 2 módulos de RAM):** **409,6 Gb/s** (`3200 MT/s × 128 bits`; equivalente a **51,2 GB/s**)
  - **Single-Channel (64 bits — 1 módulo de RAM):** **204,8 Gb/s** (`3200 MT/s × 64 bits`; equivalente a **25,6 GB/s**)
  - *Nota:* Como `dmidecode` e `lshw` exigem `sudo` para ler os slots físicos DIMM na tabela SMBIOS, execute `sudo dmidecode -t memory` para confirmar se há 2× 4 GiB (Dual-Channel = **409,6 Gb/s**) ou 1× 8 GiB (Single-Channel = **204,8 Gb/s**). Na prática, a largura de banda efetiva também é compartilhada com a CPU.

---

## CPU

- **Modelo:** AMD Ryzen 5 4600G with Radeon Graphics
- **Identificação (`lscpu`):** Arquitetura `x86_64`, Família `23`, Modelo `96`, Step `1` (arquitetura **Zen 2**, processo 7 nm, soquete AM4)
- **Virtualização:** AMD-V (`svm`)
- **Tamanhos de endereço:** 48 bits físicos, 48 bits virtuais
- **Núcleos e Threads:** **6 núcleos físicos** / **12 threads** (1 soquete, 2 threads por núcleo via SMT)
- **Frequência (GHz):**
  - **Mínima (`lscpu` / `cpufreq`):** **1,4 GHz** (`1400 MHz`)
  - **Base (`lscpu` / `cpufreq`):** **3,7 GHz** (`3700 MHz`, `bios_limit = 3700000 kHz`)
  - **Boost máximo:** Boost por hardware habilitado (`boost: 1`, `cpb: 1`); até **4,2 GHz** segundo as especificações oficiais do Ryzen 5 4600G *(o driver `acpi-cpufreq` lista 3,7 GHz como `cpuinfo_max_freq`, enquanto os estados de boost acima da base são gerenciados pelo hardware)*

### Caches da CPU
Todos os níveis possuem linha de cache (`coherency_line_size`) de **64 bytes**:

| Nível | Tipo | Tamanho por instância | Associatividade | Instâncias | Total |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L1d** | Dados | 32 KiB | 8-way | 6 (1 por núcleo) | **192 KiB** |
| **L1i** | Instruções | 32 KiB | 8-way | 6 (1 por núcleo) | **192 KiB** |
| **L2** | Unificado | 512 KiB | 8-way | 6 (1 por núcleo) | **3 MiB** |
| **L3** | Unificado | 4 MiB (`4096 KiB`) | 16-way | 2 (1 por grupo de 3 núcleos / 6 threads) | **8 MiB** |

---

## Memória RAM, Velocidades e Largura de Banda

- **Capacidade detectada (`lshw`):** **7680 MiB** (`7,5 GiB`, correspondendo a 8 GiB físicos descontando 512 MiB reservados para a VRAM da GPU integrada)
- **Memória utilizável pelo SO (`free -h` / `/proc/meminfo`):** **7,1 GiB** (`7.490.856 kB`), com **5,0 GiB** disponíveis no momento da consulta, além de **4,0 GiB** de Swap
- **Velocidade da RAM (`pp_dpm_mclk` / `pp_dpm_fclk`):**
  - **Clock real da memória (`MCLK`):** **1600 MHz** (estado ativo; mínimo ocioso de `400 MHz`) → **DDR4-3200 (3200 MT/s)**
  - **Clock do Infinity Fabric (`FCLK`):** **1600 MHz** (acoplamento 1:1 com a memória)
- **Largura de banda teórica (RAM e VRAM compartilhada em DDR4-3200):**
  - *Nota:* Em `/sys/class/kfd/kfd/topology/nodes/1/mem_banks/0/properties`, o driver KFD da GPU reporta `width 128` e `mem_clk_max 1600`. Porém, como `dmidecode` e `lshw` requerem privilégios de superusuário (`sudo dmidecode -t memory`) para ler as tabelas DMI/SMBIOS dos módulos DIMM, não foi possível confirmar diretamente se a configuração física instalada é de 1 módulo (Single-Channel) ou 2 módulos (Dual-Channel).
  - **Single-Channel (64 bits / 8 bytes por transferência):** **204,8 Gb/s** (**25,6 GB/s**)
  - **Dual-Channel (128 bits / 16 bytes por transferência — máximo suportado pela CPU):** **409,6 Gb/s** (**51,2 GB/s**)

---

## Ponto Flutuante e Instruções SIMD

### Conjuntos de Instruções Suportados (`/proc/cpuinfo`)
- **MMX / MMXEXT** (64 bits)
- **SSE, SSE2, SSE3 (`pni`), SSSE3, SSE4.1, SSE4.2, SSE4a** (registradores de **128 bits**)
- **AVX e AVX2** (registradores de **256 bits**, com caminhos de execução nativos de 256 bits por núcleo na arquitetura Zen 2)
- **FMA (`fma` / FMA3):** multiplicação e soma fundidas (*Fused Multiply-Add*) em ponto flutuante
- **F16C (`f16c`):** conversão em hardware entre meia precisão (`FP16`) e precisão simples (`FP32`)
- **AVX-512:** não suportado (ausente nas flags)

### Tamanhos de Ponto Flutuante e Capacidade por Vetor SIMD
- **16 bits (`FP16`):** conversão em hardware via `F16C`
- **32 bits (`FP32` — precisão simples):**
  - Vetor de **128 bits (SSE):** **4** valores `FP32` simultâneos
  - Vetor de **256 bits (AVX/AVX2/FMA):** **8** valores `FP32` simultâneos
- **64 bits (`FP64` — precisão dupla):**
  - Vetor de **128 bits (SSE2):** **2** valores `FP64` simultâneos
  - Vetor de **256 bits (AVX/AVX2/FMA):** **4** valores `FP64` simultâneos
- **80 bits (precisão estendida):** suportado via FPU `x87` legada (`fpu`)

---

## ALUs de Ponto Flutuante (GPU e CPU)

### GPU — Radeon Vega 7 (448 ALUs / Stream Processors FP32)
- **Estrutura por Compute Unit (CU) na arquitetura Vega (GCN 5 / GFX9):**
  - **4 unidades vetoriais SIMD** por CU (`simd_per_cu = 4`)
  - **16 ALUs (lanes) de 32 bits** por SIMD (wavefront de 64 threads executado em 4 ciclos por SIMD)
  - **64 ALUs FP32 (Stream Processors) por CU** (`4 × 16`)
- **Total na GPU (7 CUs / 28 SIMDs):**
  - **ALUs de ponto flutuante FP32 (Stream Processors):** **448** (`7 × 4 × 16`)
  - **Capacidade teórica por precisão (no clock máximo de `1,9 GHz`):**
    - **FP32 (32 bits):** **448 ALUs** (taxa `1×`, 2 FLOPs/ciclo com FMA) → **~1,70 TFLOPS**
    - **FP16 (16 bits — packed math):** taxa **`2×`** por ALU (equivale a **896 operações FP16** simultâneas/ciclo, ou até 1.792 FLOPs/ciclo com FMA) → **~3,40 TFLOPS**
    - **FP64 (64 bits):** taxa **`1/16`** do FP32 (Vega de consumo) → **~106 GFLOPS**

### CPU — AMD Ryzen 5 4600G (Arquitetura Zen 2, 6 núcleos / 12 threads)
Em CPUs x86, o processamento de ponto flutuante ocorre na **FPU** por meio de **pipelines vetoriais SIMD de 256 bits** (as 12 threads via SMT compartilham os mesmos recursos físicos dos 6 núcleos):

- **Por núcleo físico (Zen 2):**
  - **4 pipelines na FPU (`FP0`, `FP1`, `FP2`, `FP3`):**
    - **2 pipelines matemáticos de 256 bits (`FP0` e `FP1`)** com suporte a **FMA, FMUL e FADD** (AVX/AVX2 de 256 bits em 1 ciclo)
    - **2 pipelines auxiliares (`FP2` e `FP3`)** para demais operações de FPU, deslocamentos/manipulação e *stores* de ponto flutuante
  - **Pistas/ALUs vetoriais equivalentes de ponto flutuante por núcleo** (nos 2 pipelines FMA de 256 bits):
    - **FP32 (32 bits):** **16 pistas FP32/núcleo** (`2 × 256 / 32`; até **32 FLOPs FP32/ciclo** com FMA)
    - **FP64 (64 bits):** **8 pistas FP64/núcleo** (`2 × 256 / 64`; até **16 FLOPs FP64/ciclo** com FMA)
- **Total na CPU (6 núcleos físicos):**
  - **Total de pipelines FPU:** **24 pipelines** (`6 × 4`), sendo **12 pipelines matemáticos FMA/FMUL/FADD de 256 bits** (`6 × 2`)
  - **Total de pistas/ALUs vetoriais FP32 simultâneas:** **96 pistas FP32** (`6 × 16`; **192 FLOPs FP32/ciclo** no total com FMA)
  - **Total de pistas/ALUs vetoriais FP64 simultâneas:** **48 pistas FP64** (`6 × 8`; **96 FLOPs FP64/ciclo** no total com FMA)
