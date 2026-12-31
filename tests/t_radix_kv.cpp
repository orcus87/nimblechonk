// t_radix_kv.cpp — Unit tests for Wave B:
//   1. GPU attn_compact_window (FP32 & FP8, non-overlapping & overlapping sink+tail)
//   2. YAML config parsing & dumping for kv_window, kv_sink, vram_reserve_soft_mb, dense_fp8, mtp_spec
//   3. Multi-branch Radix Trie structural tests via public snapshot/eviction/edge invariants
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "api/http_proto.h"
#include "api/http_server.h"
#include "config/yaml_config.h"
#include "kernels/gpu/attn.h"
#include "kernels/gpu/cuda.h"
#include "radix/radix_cache.h"
#include "telemetry/reporter.h"
#include "update/updater.h"
#include "vision/img_decode.h"

using namespace nc;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* name) {
    if (ok) {
        g_pass++;
        printf("[PASS] %s\n", name);
    } else {
        g_fail++;
        printf("[FAIL] %s\n", name);
    }
}

static void test_attn_compact(bool fp8, int len, int sink, int tail, const char* label) {
    gpu::AttDims d{};
    d.dim = 64;
    d.heads = 4;
    d.head_dim = 128;
    d.idx_heads = 2;
    d.idx_dim = 64;
    d.idx_topk = 64;
    d.idx_eps = 1e-5f;

    std::vector<f32> ones_d(d.dim, 1.0f), zeros_d(d.dim, 0.0f);
    std::vector<f32> ones_k(d.idx_dim, 1.0f), zeros_k(d.idx_dim, 0.0f);

    gpu::AttOpts ao{};
    ao.fp8 = fp8;
    ao.grow = false;

    gpu::AttCore* att = gpu::attn_create(d, ones_d, zeros_d, ones_k, zeros_k, 512, ao);
    gpu::AttCacheLayout lay = gpu::attn_cache_layout(att);

    // Fill each array with a unique deterministic byte pattern per (array, row, byte_offset)
    std::vector<std::vector<u8>> src(lay.n_arrays);
    std::vector<const void*> src_ptrs(lay.n_arrays);
    for (int a = 0; a < lay.n_arrays; ++a) {
        src[a].resize((size_t)len * lay.stride[a]);
        for (int r = 0; r < len; ++r) {
            u8* row = src[a].data() + (size_t)r * lay.stride[a];
            for (size_t j = 0; j < lay.stride[a]; ++j) {
                row[j] = (u8)(((r * 37 + a * 101 + (int)j * 13) ^ 0x5A) & 0xFF);
            }
        }
        src_ptrs[a] = src[a].data();
    }

    gpu::attn_import(att, 0, len, src_ptrs.data());
    check(gpu::attn_len(att) == len, (std::string(label) + ": import len").c_str());

    gpu::attn_compact_window(att, sink, tail);
    gpu::sync();
    const int want_len = sink + tail;
    check(gpu::attn_len(att) == want_len, (std::string(label) + ": compacted len").c_str());

    std::vector<std::vector<u8>> dst(lay.n_arrays);
    std::vector<void*> dst_ptrs(lay.n_arrays);
    for (int a = 0; a < lay.n_arrays; ++a) {
        dst[a].resize((size_t)want_len * lay.stride[a], 0);
        dst_ptrs[a] = dst[a].data();
    }
    gpu::attn_export(att, 0, want_len, dst_ptrs.data());

    bool exact = true;
    const int src_tail0 = len - tail;
    for (int a = 0; a < lay.n_arrays && exact; ++a) {
        const size_t st = lay.stride[a];
        // Check sink rows [0..sink)
        if (sink > 0 && memcmp(dst[a].data(), src[a].data(), (size_t)sink * st) != 0) exact = false;
        // Check tail rows [sink..sink+tail) == orig [len-tail..len)
        if (tail > 0 && memcmp(dst[a].data() + (size_t)sink * st,
                               src[a].data() + (size_t)src_tail0 * st,
                               (size_t)tail * st) != 0) exact = false;
    }
    check(exact, (std::string(label) + ": byte-exact sink+tail preservation").c_str());
    gpu::attn_destroy(att);
}

static void test_yaml_config() {
    const std::string yaml = R"(
memory:
  vram_reserve_hard_mb: 300.0
  vram_reserve_soft_mb: 352.0
  kv_window: 8192
  kv_sink: 64
core:
  dense_fp8: true
  mtp_spec: true
)";
    NimbleConfig cfg;
    std::string err;
    bool ok = parse_yaml_config(yaml, cfg, &err);
    check(ok, "yaml_config: parse Wave B fields");
    check(cfg.memory.vram_reserve_hard_mb == 300.0 && cfg.memory.vram_reserve_soft_mb == 352.0,
          "yaml_config: hard/soft VRAM floors");
    check(cfg.memory.kv_window == 8192 && cfg.memory.kv_sink == 64,
          "yaml_config: kv_window & kv_sink");
    check(cfg.core.dense_fp8 && cfg.core.mtp_spec,
          "yaml_config: dense_fp8 & mtp_spec");

    std::string dumped = dump_yaml_config(cfg, "test");
    NimbleConfig round;
    bool ok2 = parse_yaml_config(dumped, round, &err);
    check(ok2 && round.memory.kv_window == 8192 && round.memory.kv_sink == 64 &&
          round.core.dense_fp8 && round.core.mtp_spec &&
          round.memory.vram_reserve_soft_mb == 352.0,
          "yaml_config: round-trip dump->parse");
}

static void test_handling_and_radix_helpers() {
    // 1. StopFilter holdback across streaming chunks (never leaks partial stop prefix)
    {
        StopFilter sf({"</END>", "STOP"});
        std::string out;
        out += sf.push("Hello ");
        out += sf.push("world</E");
        check(!sf.hit && out == "Hello wor", "StopFilter: holds back partial stop suffix");
        out += sf.push("ND>trailing");
        check(sf.hit && out == "Hello world", "StopFilter: truncates cleanly at stop without leak");
        out += sf.flush();
        check(out == "Hello world", "StopFilter: flush after hit returns empty");
    }
    {
        StopFilter sf({"</END>"});
        std::string out;
        out += sf.push("Clean </E");
        out += sf.push("xit text");
        out += sf.flush();
        check(!sf.hit && out == "Clean </Exit text", "StopFilter: flushes non-matching prefix cleanly");
    }

    // 2. Semantic JSON equivalence in same_tool_calls (reordered keys, whitespace, "" == "{}")
    {
        std::vector<ToolCall> a = {{"read", "{\"path\": \"/a/b.txt\", \"limit\": 100}"}};
        std::vector<ToolCall> b = {{"read", "{\"limit\":100,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> c = {{"read", "{\"limit\":200,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> d = {{"web",  "{\"limit\":100,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> e1 = {{"ping", ""}};
        std::vector<ToolCall> e2 = {{"ping", "{ }"}};
        check(same_tool_calls(a, b), "same_tool_calls: key-order & whitespace invariant");
        check(!same_tool_calls(a, c), "same_tool_calls: detects value mismatch");
        check(!same_tool_calls(a, d), "same_tool_calls: detects tool name rewrite");
        check(same_tool_calls(e1, e2), "same_tool_calls: treats empty args == '{}'");
        check(normalize_tools_json("").empty() && normalize_tools_json(" [] ").empty() &&
              normalize_tools_json("null").empty(), "tools cache key: empty schema variants agree");
        check(normalize_tools_json("[{\"name\":\"x\"}]") == "[{\"name\":\"x\"}]",
              "tools cache key: non-empty schema is preserved");
    }

    // 3. Disk prefix deduplication must not erase a distinct conversation branch.
    {
        auto make_conv = [](const char* user, const char* answer) {
            SavedConv sc;
            sc.eos = true;
            sc.msgs.push_back({"user", user});
            sc.content = answer;
            return sc;
        };

        DiskRadixEntry ancestor, descendant;
        ancestor.ids = {1, 2, 3};
        descendant.ids = {1, 2, 3, 4};
        check(disk_entry_superseded_by_prefix(ancestor, descendant),
              "disk dedup: plain token prefix can be superseded");

        ancestor.has_conv = descendant.has_conv = true;
        ancestor.conv = make_conv("hello", "answer");
        descendant.conv = ancestor.conv;
        descendant.conv.msgs.push_back({"assistant", "answer"});
        descendant.conv.msgs.push_back({"user", "next"});
        descendant.conv.content = "next answer";
        check(!disk_entry_superseded_by_prefix(ancestor, descendant),
              "disk dedup: conversation snapshot survives a continuation");

        DiskRadixEntry other = descendant;
        other.conv = make_conv("a different request", "other answer");
        check(!disk_entry_superseded_by_prefix(ancestor, other),
              "disk dedup: distinct conversation prefix is retained");
        DiskRadixEntry fork = descendant;
        fork.conv.msgs.back().content = "a divergent follow-up";
        check(!disk_entry_superseded_by_prefix(ancestor, fork),
              "disk dedup: divergent continuation retains branch-point snapshot");
        check(!disk_entry_superseded_by_prefix(descendant, ancestor),
              "disk dedup: longer entry is not superseded by its prefix");
    }

    // 4. Base64 & data-URL parser
    {
        std::string mime, err;
        std::vector<u8> bytes;
        bool ok = vision::parse_data_url("data:image/png;base64,SGVsbG8=", mime, bytes, &err);
        check(ok && mime == "image/png" && bytes.size() == 5 && memcmp(bytes.data(), "Hello", 5) == 0,
              "vision::parse_data_url: decodes valid base64 data URI");
        check(!vision::parse_data_url("https://example.com/a.png", mime, bytes, &err),
              "vision::parse_data_url: rejects non-data URLs cleanly");
    }

    // 5. Telemetry installation ID, overwrite reset, spool persistence, and semver comparison
    {
        std::string tmp_id = "/tmp/nc_test_iid_" + std::to_string(getpid());
        std::string tmp_spool = "/tmp/nc_test_spool_" + std::to_string(getpid()) + ".json";
        remove(tmp_id.c_str());
        remove(tmp_spool.c_str());

        std::string id1 = load_or_create_installation_id(tmp_id);
        std::string id1_again = load_or_create_installation_id(tmp_id);
        check(valid_installation_id(id1) && id1 == id1_again,
              "telemetry: 48-hex installation_id created and persisted");

        std::string id2 = reset_installation_id(tmp_id);
        std::string id2_read = load_or_create_installation_id(tmp_id);
        check(valid_installation_id(id2) && id2 != id1 && id2 == id2_read,
              "telemetry: reset_installation_id strictly overwrites without appending");

        NimbleConfig tcfg;
        tcfg.telemetry.id_path = tmp_id;
        tcfg.telemetry.spool_path = tmp_spool;
        tcfg.telemetry.offline = true;
        tcfg.telemetry.extended = false;
        TelemetryHardwareInfo hw;
        hw.gpu_name = "RTX 5070 Ti";
        hw.model_name = "mistral-5-nano-heretic-mxfp4";
        {
            StatsReporter rep;
            rep.init(tcfg, "", hw);
            rep.record_generation(1234, 185.5, 3450.0);
            rep.record_error("parse_error");
            std::string basic_json = rep.build_payload_json(utc_day_string());
            check(basic_json.find("\"tokens\":1234") != std::string::npos &&
                  basic_json.find("\"extended\"") == std::string::npos,
                  "telemetry: basic payload contains tokens and omits extended");
            check(rep.flush_pending(true) == 0, "telemetry: --offline suppresses network flush");
        }
        {
            tcfg.telemetry.extended = true;
            StatsReporter rep2;
            rep2.init(tcfg, "", hw);
            std::string ext_json = rep2.build_payload_json(utc_day_string());
            check(ext_json.find("\"tokens\":1234") != std::string::npos &&
                  ext_json.find("\"extended\"") != std::string::npos &&
                  ext_json.find("\"parse_error\":1") != std::string::npos,
                  "telemetry: spool reloads across restarts and includes extended when opted in");
        }
        remove(tmp_id.c_str());
        remove(tmp_spool.c_str());

        check(compare_semver("1.2.3", "1.2.4") < 0 &&
              compare_semver("v1.2.3", "1.2.3") == 0 &&
              compare_semver("1.3.0", "v1.2.9") > 0,
              "updater: compare_semver handles v-prefix and major/minor/patch");
    }

    // 6. v1.2.5 stability regression tests: malformed messages, tool_call JSON, StopFilter 1-char splits
    {
        std::vector<ChatMessage> out;
        std::string err;
        Json bad_empty = Json::parse("[]", 2);
        check(!parse_messages_json(bad_empty, out, err) && !err.empty(),
              "http_proto: rejects empty messages array cleanly");

        err.clear();
        const char* bad_img_raw = "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{}}]}]";
        Json bad_img = Json::parse(bad_img_raw, strlen(bad_img_raw));
        check(!parse_messages_json(bad_img, out, err) && !err.empty(),
              "http_proto: rejects missing image_url cleanly");

        StopFilter sf({"<|STOP|>"});
        std::string acc;
        const std::string input = "abc<|STOP|>xyz";
        for (char c : input) {
            std::string piece(1, c);
            acc += sf.push(piece);
            if (sf.hit) break;
        }
        check(sf.hit && acc == "abc", "StopFilter: handles 1-byte streaming stop boundary");
        check(sf.flush().empty(), "StopFilter: empty flush after 1-byte hit");
    }
}

int main() {
    gpu::init();
    // Non-overlapping compaction (sink=16, tail=64, len=300 -> src_tail0=236 > 80)
    test_attn_compact(false, 300, 16, 64, "FP32 non-overlap");
    test_attn_compact(true,  300, 16, 64, "FP8 non-overlap");
    // Overlapping compaction (sink=32, tail=200, len=250 -> dst [32..232) overlaps src [50..250)!)
    test_attn_compact(false, 250, 32, 200, "FP32 overlap");
    test_attn_compact(true,  250, 32, 200, "FP8 overlap");
    // Zero sink edge case
    test_attn_compact(true,  200, 0, 128, "FP8 zero-sink");
    test_yaml_config();
    test_handling_and_radix_helpers();

    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
