// runtime.h — Core Runtime orchestration: Engine, Tiers, CPU experts, Vision, Drafter, Guardrails & RadixCache.
// All CUDA / Tier / Engine calls must execute on the thread that called Runtime::init().
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "api/telemetry.h"
#include "config/yaml_config.h"
#include "engine/engine.h"
#include "engine/sampler.h"
#include "kernels/cpu/cpuexp.h"
#include "load/ckpt.h"
#include "radix/radix_cache.h"
#include "spec/dflash2.h"
#include "spec/draftgen.h"
#include "spec/mtpdraft.h"
#include "tier/tier.h"
#include "tier/tprov.h"
#include "tokenizer/chat.h"
#include "tokenizer/tekken.h"
#include "vision/vision.h"

namespace nc {

struct RunResult {
    int n_prompt = 0;
    int n_cached = 0;
    int n_gen = 0;
    double t_prefill = 0.0;
    double t_gen = 0.0;
    std::string finish_reason = "length";
    std::string cache_mode = "cold-reset";
    bool hit_eos = false;
    Tiers::Stats t0, t1, t2;
};

struct Runtime {
    Checkpoint ck;
    Tekken tok;
    std::unique_ptr<Engine> eng;
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<TierProvider> tprov;
    EngineOptions eo;
    TierOptions to;
    TierProviderOptions tpo;
    IngestOptions io;
    int ingest_min = 150;
    bool use_draft_head = true;
    bool use_gpu_sample = true;
    MtpSpec mtp_spec;
    MtpPolicy mtp_policy;
    std::unique_ptr<DFlash2Gen> dflash;
    DFlash2Config dflash_cfg;
    std::unique_ptr<vision::VisionEncoder> vision;
    struct VisionCacheEntry {
        u64 hash = 0;
        u64 last_used = 0;
        std::shared_ptr<vision::EncodedImage> img;
    };
    std::vector<VisionCacheEntry> vision_cache;
    u64 vision_cache_clock = 0;
    u64 vision_encoded_total = 0;
    double vision_last_ms = 0.0;
    int eos_id = 2;
    RadixCache radix;
    std::atomic<bool>* stop_flag = nullptr;

    // Resource guardrails (hard + soft caps)
    double ram_limit_gib = 24.0;
    double ram_reserve_hard_gib = 3.0;
    double ram_reserve_soft_gib = 4.0;
    double vram_reserve_hard_mb = 300.0;
    double vram_reserve_soft_mb = 352.0;
    int kv_window = 0;
    int kv_sink = 64;
    int cpu_hard_cap_pct = 90;
    int cpu_soft_cap_pct = 80;
    int phys_cores_total = 1;
    int hard_threads = 1;
    int soft_threads = 1;
    int phys_cores_used = 1;

    void init(const NimbleConfig& cfg, const std::string& exe_dir, const std::string& root_dir,
              std::atomic<bool>* stop_flag_in = nullptr);
    void enforce_resource_guardrails();
    bool maybe_compact_kv_window();
    void save_usage();
    void update_telemetry(Telemetry& tele);
    void clear_kv_and_ckpts();

    static std::string tier_summary(const Tiers::Stats& a, const Tiers::Stats& b, int n_gen);

    std::shared_ptr<vision::EncodedImage> encode_image_cached(const ContentPart& part, std::string& err,
                                                              Telemetry* tele = nullptr,
                                                              const std::function<bool()>& is_cancelled = {},
                                                              const std::function<void(int, int)>& on_layer = {});

    RunResult run_with_prefix(const std::vector<int>& ids, size_t common, const std::string& cache_mode,
                              const SamplerParams& sp, int max_new, bool save_ckpt,
                              Telemetry* tele, const std::function<bool(int)>& on_token,
                              const std::function<void(int, int)>& on_prefill_progress = {},
                              const std::function<bool()>& is_cancelled = {},
                              size_t sys_anchor = 0,
                              const f32* const* embed_override = nullptr);

    RunResult run_completion(const std::vector<int>& ids, const SamplerParams& sp, int max_new,
                             bool reuse_kv, const std::function<bool(int)>& on_token,
                             Telemetry* tele = nullptr,
                             const std::function<void(int, int)>& on_prefill_progress = {},
                             const std::function<bool()>& is_cancelled = {});

    RunResult run_chat_completion(const std::vector<ChatMessage>& msgs, const std::string& effort,
                                  std::string tools_json, const SamplerParams& sp, int max_new,
                                  Telemetry* tele, const std::function<bool(int)>& on_token,
                                  const std::function<void(int, int)>& on_prefill_progress = {},
                                  const std::function<bool()>& is_cancelled = {});
};

} // namespace nc
