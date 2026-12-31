// yaml_config.h — Zero-dependency nested YAML configuration for NimbleChonk.
// Supports 2-space (or consistent) indentation maps, # comments, quoted/unquoted strings,
// booleans (true/false/on/off/yes/no), ints, floats, ~/null, ${VAR} env expansion, and ~/ home expansion.
#pragma once

#include <map>
#include <string>

namespace nc {

struct NimbleConfig {
    // [model]
    struct {
        std::string checkpoint = "~/models/heretic-mxfp4";
        std::string name = "mistral-5-nano-heretic-mxfp4";
        std::string effort = "low"; // low | high | max
    } model;

    // [memory]
    struct {
        double ram_limit_gib = 0.0;          // 0 = auto (total system RAM - ram_reserve_soft_gib, i.e. total - 4 GiB); >0 = explicit GiB cap
        double ram_reserve_hard_gib = 3.0;   // HARD floor: always keep >= 3.0 GiB MemAvailable free
        double ram_reserve_soft_gib = 4.0;   // SOFT target: evict RAM radix checkpoints when MemAvailable dips below
        double vram_reserve_hard_mb = 300.0; // HARD NVML floor (EngineOptions::vram_floor): >= 300 MiB free on GPU
        double vram_reserve_soft_mb = 352.0; // SOFT reserve (EngineOptions::vram_reserve & vram_headroom)
        double vram_gb = 0.0;                // 0 = auto-fill remaining VRAM; >0 = explicit cap
        int max_ctx = 524288;                // Context window (2^19 = 512K default with kv_host_kv; up to 1048576)
        int kv_window = 0;                   // DuoAttention Sink+Window KV cap (0 = off / full DSA; e.g. 16384 bounds KV VRAM)
        int kv_sink = 64;                    // Attention sink tokens preserved at pos 0 when kv_window > 0
        bool kv_fp8 = true;
        bool kv_host_kv = false;             // Optional zero-copy PCIe host-mapped FP8 K/V (saves VRAM on 8-12GB GPUs, slower prefill)
        bool iq_fp8 = true;
        bool kv_grow = true;
        bool lock_memory = true;
    } memory;

    // [core]
    struct {
        bool pack12 = true;               // 12-bit lossless BF16 dense packing
        bool dense_fp8 = true;            // Quantize BF16 GDP dense matrices to MXFP8 E4M3 (+1.06 GB VRAM -> +320 hot MXFP4 experts)
        bool gdp_nvfp4 = true;            // Quantize GDP wqkvg to RHT-128 NVFP4 (4.5 bpw, wo kept MXFP8): 100% Top-1, +850 MiB VRAM!
        bool head_q6 = false;             // Quantize lm_head to RHT-64 6-bit (6.5 bpw, 99.61% Top-1, saves ~720 MiB vs head2+draft)
        bool head_fp8 = false;            // Quantize lm_head to MXFP8 independently of dflash_taps
        bool fuse_db = true;
        bool head2 = true;                // Two-pass certified output head
        bool draft_head = true;           // Certified 2-bit speculative output head
        bool ffn1 = true;                 // Single-launch sparse-column FFN
        bool ffn_cols = true;
        bool graphs = true;               // Host-gated CUDA graphs
        bool bell = true;                 // Doorbell overlap
        int bell_limit_us = 4000;
        int threads = 0;                  // 0 = auto physical cores capped by cpu_hard_cap_pct
        int cpu_hard_cap_pct = 90;        // Hard cap as % of physical cores (90% of 12C = 10 physical cores max)
        int cpu_soft_cap_pct = 80;        // Soft cap as % of physical cores under high system loadavg
        bool thread_placement = true;
        int emb_cache = 32768;
        int mix0_cache = 1024;
        int ingest_min_tokens = 150;
        double ingest_keep_ram_gb = 3.0;
        bool gpu_sample = true;
        bool mtp_spec = true;             // Built-in MTP B=2 speculation (200+ tok/s warm decode; auto-disabled if dflash2.enabled)
        int mtp_experts = 192;            // Hot MTP routed experts in VRAM (64..512; 192 maximizes trunk VRAM & warm tok/s)
        int mtp_bits = 2;                 // MTP expert precision (2 or 4 bits)
        int slab_chunk = 32;
        int gpu_experts = -1;             // -1 = auto
        double handover_mb = 256.0;
        double headroom_mb = -1.0;        // < 0 -> mirrors memory.vram_reserve_soft_mb
        bool quiet = false;
    } core;

    // [platform]
    struct {
        bool rt_io_thread = false;        // Best-effort SCHED_FIFO prio 10 on bounded io_uring CQE reaper only
    } platform;

    // [tiering]
    struct {
        double half_life_tokens = 50.0;
        int lookahead = 6;
        double lookahead_min_loads = 5.0;
        int rebalance_moves = 2;
        int rebalance_moves_starved = 4;
        double rebalance_starved_loads = 20.0;
        double promote_margin = 10.0;
        std::string demote = "ssd";       // ssd | ram
        std::string place_by = "conv";    // conv | uses
        std::string evict_by = "use";     // use | heat
        int ram_classes = 16;
        int miss_split = 16;
        bool warm = true;
        std::string topics = "auto";      // auto | off | PATH
        bool topics_any_ident = true;     // Allow base routing topics on abliterated/fine-tuned ckpts
        std::string route_map = "auto";   // auto | off | PATH
        std::string expfile = "auto";     // auto | off | PATH
        std::string expfile2 = "auto";    // auto | off | PATH
        std::string usage_path = "data/usage.bin";
        std::string kernel_cache = "data/kernel-cache";
        int warm_guess = 6;
    } tiering;

    // [dflash2]
    struct {
        bool enabled = false;
        std::string model_dir = "~/models/dflash2-nano";
        std::string quant = "q4";         // q4 | fp8 | bf16
        int verify_k = 4;                 // 2..8 tokens verified per target pass
        int draft_block = 4;              // 4 | 8 | 16
        int tap_mode = 0;                 // 0..3
        double miss_gate = 2.5;           // Auto-bypass when rolling SSD misses/tok > miss_gate (0 = off)
        bool use_selector = true;
        int selector_top_k = 16;
    } dflash2;

    // [radix]
    struct {
        bool enabled = true;
        bool msg_continue = true;
        int max_checkpoints = 12;         // ~30.2 MB host RAM per GDP mixer-state checkpoint
        int min_checkpoint_tokens = 64;
        int checkpoint_stride = 128;
        bool disk_spillover = true;       // Spill/restore sessions on NVMe via O_DIRECT + CRC
        std::string disk_cache_dir = "data/radix-cache";
        double disk_cache_max_gb = 8.0;
        int disk_min_tokens = 1024;      // idle/background spills; conversation switches always preserve completed chats
    } radix;

    // [server]
    struct {
        std::string host = "127.0.0.1";
        int port = 4001;
        int default_max_tokens = 8192;
        std::string web_dir = "handling/web-svelte/build";
        std::string api_key;                 // optional Bearer token (empty = open localhost)
    } server;

    // [updates]
    struct {
        bool auto_update = false;            // Consented in install.sh ("Auto update (recommended)? [Y/n]")
        bool check_on_startup = true;        // Passive update-available notice (skipped under --offline)
        std::string repo = "hamb1y/nimblechonk";
    } updates;

    // [telemetry]
    struct {
        bool offline = false;                // --offline disables all outbound telemetry & update checks
        bool extended = false;               // Opt-in extended telemetry (prompted in install.sh)
        std::string endpoint;                // hamb1y/stats collector origin (override via NIMBLECHONK_STATS_URL)
        std::string id_path = "~/.config/nimblechonk/installation_id";
        std::string spool_path = "~/.cache/nimblechonk/telemetry_spool.json";
    } telemetry;
};

// Expand ${VAR} environment variables and leading ~/ home directory.
std::string expand_yaml_string(const std::string& raw);

// Parse YAML text into a NimbleConfig. Existing values in cfg are preserved for omitted keys.
bool parse_yaml_config(const std::string& text, NimbleConfig& cfg, std::string* err_out = nullptr);

// Load YAML file from disk into NimbleConfig.
bool load_yaml_config(const std::string& path, NimbleConfig& cfg, std::string* err_out = nullptr);

// Find default config file (~/.config/nimblechonk/config.yaml, then repo config/nimblechonk.example.yaml).
std::string find_default_config(const std::string& root_dir);

// Apply CLI --key=val / --key val overrides on top of cfg.
void apply_cli_overrides(NimbleConfig& cfg, const std::map<std::string, std::string>& kv);

// Serialize effective NimbleConfig to clean documented YAML.
std::string dump_yaml_config(const NimbleConfig& cfg, const std::string& source_note = "");

} // namespace nc
