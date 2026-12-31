// radix_cache.cpp — Multi-Branch Compressed-Edge Radix Trie + Message-Level Continuation +
// Turn-Level Rewind + Identity-Checked Ancestor-Superseding NVMe Spillover.
#include "radix/radix_cache.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>

#include "load/json.h"

namespace nc {
namespace {

constexpr char kDiskIndexMagic[8] = {'N', 'C', 'R', 'X', 'I', 'D', 'X', '1'};

u64 hash_token_ids(const std::vector<int>& ids) {
    u64 h = 0xCBF29CE484222325ull;
    for (int id : ids) {
        u64 v = (u64)(u32)id;
        h ^= v;
        h *= 0x100000001B3ull;
    }
    h ^= (u64)ids.size() * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 33);
}

bool mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' || i + 1 == dir.size()) {
            if (cur == "/") continue;
            struct stat st{};
            if (stat(cur.c_str(), &st) != 0) {
                if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
            }
        }
    }
    return true;
}

std::string strip_json_ws_outside_quotes(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_str = false;
    bool esc = false;
    for (char c : s) {
        if (in_str) {
            out.push_back(c);
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            out.push_back(c);
            if (c == '"') in_str = true;
        }
    }
    return out;
}

bool json_equal(const Json& a, const Json& b) {
    if (a.type() != b.type()) return false;
    switch (a.type()) {
        case Json::NUL: return true;
        case Json::BOOL: return a.as_bool() == b.as_bool();
        case Json::NUM:
            if (a.is_int() && b.is_int()) return a.as_i64() == b.as_i64();
            return std::fabs(a.as_double() - b.as_double()) <= 1e-12 * std::max(1.0, std::max(std::fabs(a.as_double()), std::fabs(b.as_double())));
        case Json::STR: return a.as_string() == b.as_string();
        case Json::ARR:
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (!json_equal(a.at(i), b.at(i))) return false;
            return true;
        case Json::OBJ:
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                const Json* bv = b.find(a.key(i));
                if (!bv || !json_equal(a.at(i), *bv)) return false;
            }
            return true;
    }
    return false;
}

bool semantic_json_args_equal(const std::string& a_raw, const std::string& b_raw) {
    std::string sa = strip_space(a_raw);
    std::string sb = strip_space(b_raw);
    if (sa.empty()) sa = "{}";
    if (sb.empty()) sb = "{}";
    if (sa == sb) return true;
    std::string wa = strip_json_ws_outside_quotes(sa);
    std::string wb = strip_json_ws_outside_quotes(sb);
    if (wa == wb) return true;
    // Try structural JSON comparison (key-order & formatting independent)
    try {
        SoftErrors se;
        Json ja = Json::parse(sa.data(), sa.size());
        Json jb = Json::parse(sb.data(), sb.size());
        return json_equal(ja, jb);
    } catch (...) {
        return false;
    }
}

bool same_parts(const std::vector<ContentPart>& a, const std::vector<ContentPart>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].kind != b[i].kind) return false;
        if (a[i].kind == ContentPart::IMAGE) {
            if (a[i].hash != b[i].hash) return false;
        } else {
            if (strip_space(a[i].text) != strip_space(b[i].text)) return false;
        }
    }
    return true;
}

bool same_message_prefix(const std::vector<ChatMessage>& a, const std::vector<ChatMessage>& b,
                         size_t count, std::string* diff_out = nullptr) {
    if (a.size() < count || b.size() < count) {
        if (diff_out) *diff_out = "msg count shorter than cached history";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (a[i].role != b[i].role) {
            if (diff_out) *diff_out = "msg[" + std::to_string(i) + "] role changed (" + a[i].role + "->" + b[i].role + ")";
            return false;
        }
        if (strip_space(a[i].content) != strip_space(b[i].content)) {
            if (diff_out) *diff_out = "msg[" + std::to_string(i) + "] content changed";
            return false;
        }
        if (!same_parts(a[i].parts, b[i].parts)) {
            if (diff_out) *diff_out = "msg[" + std::to_string(i) + "] multimodal parts changed";
            return false;
        }
        if (!same_tool_calls(a[i].tool_calls, b[i].tool_calls)) {
            if (diff_out) *diff_out = "msg[" + std::to_string(i) + "] tool_calls changed";
            return false;
        }
    }
    return true;
}

bool conv_matches_prefix(const SavedConv& sc, const std::vector<ChatMessage>& msgs,
                         const std::string& effort, const std::string& tools_json,
                         std::string* reason_out = nullptr) {
    const size_t n = sc.msgs.size();
    if (!sc.eos) {
        if (reason_out) *reason_out = "previous turn did not reach EOS";
        return false;
    }
    if (effort != sc.effort) {
        if (reason_out) *reason_out = "reasoning_effort changed (" + sc.effort + "->" + effort + ")";
        return false;
    }
    if (normalize_tools_json(tools_json) != normalize_tools_json(sc.tools_json)) {
        if (reason_out) *reason_out = "tools schema changed";
        return false;
    }
    if (msgs.size() < n + 2) {
        if (reason_out) *reason_out = "message list shorter (" + std::to_string(msgs.size()) + " < " + std::to_string(n + 2) + ")";
        return false;
    }
    if (!same_message_prefix(sc.msgs, msgs, n, reason_out)) return false;

    const ChatMessage& am = msgs[n];
    if (am.role != "assistant") {
        if (reason_out) *reason_out = "msg[" + std::to_string(n) + "] expected assistant, got " + am.role;
        return false;
    }
    if (strip_space(am.content) != strip_space(sc.content)) {
        if (reason_out) *reason_out = "msg[" + std::to_string(n) + "] assistant content mutated";
        return false;
    }
    if (!same_tool_calls(am.tool_calls, sc.calls)) {
        if (reason_out) {
            std::string detail = "msg[" + std::to_string(n) + "] assistant tool_calls mutated";
            if (am.tool_calls.size() == sc.calls.size()) {
                for (size_t k = 0; k < sc.calls.size(); ++k) {
                    if (strip_space(sc.calls[k].name) != strip_space(am.tool_calls[k].name)) {
                        detail += " (" + sc.calls[k].name + "->" + am.tool_calls[k].name + ")";
                        break;
                    }
                }
            }
            *reason_out = std::move(detail);
        }
        return false;
    }
    if (!am.reasoning.empty() && strip_space(am.reasoning) != strip_space(sc.reasoning)) {
        if (reason_out) *reason_out = "msg[" + std::to_string(n) + "] assistant reasoning mutated";
        return false;
    }
    const std::string& next_role = msgs[n + 1].role;
    if (next_role != "user" && !(next_role == "tool" && !sc.calls.empty())) {
        if (reason_out) *reason_out = "msg[" + std::to_string(n + 1) + "] unexpected role " + next_role;
        return false;
    }
    return true;
}

} // namespace

bool same_tool_calls(const std::vector<ToolCall>& a, const std::vector<ToolCall>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (strip_space(a[i].name) != strip_space(b[i].name)) return false;
        if (!semantic_json_args_equal(a[i].arguments, b[i].arguments)) return false;
    }
    return true;
}

bool disk_entry_superseded_by_prefix(const DiskRadixEntry& ancestor, const DiskRadixEntry& descendant) {
    if (ancestor.ids.size() >= descendant.ids.size() ||
        !std::equal(ancestor.ids.begin(), ancestor.ids.end(), descendant.ids.begin()))
        return false;
    // A plain prefix checkpoint is redundant once a longer snapshot exists. Never
    // supersede a conversation snapshot: a later follow-up may diverge at its tip.
    return !ancestor.has_conv;
}

void render_messages_tail(const Tekken& tok, const std::vector<ChatMessage>& msgs,
                          size_t first, std::vector<int>& out_ids) {
    for (size_t i = first; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (chat_implied_turn(msgs, i)) out_ids.push_back(tok.eos);
        if (m.role == "tool") chat_tool_result(tok, m.content, out_ids);
        else if (m.role == "user") chat_user(tok, m.content, out_ids);
        else chat_assistant(tok, m, out_ids);
    }
}

RadixCache::RadixCache() : root_(std::make_unique<RadixNode>()) {}

// =================================================================================================
// Multi-Branch Compressed-Edge Radix Trie helpers
// =================================================================================================

RadixNode* RadixCache::trie_insert_path(const std::vector<int>& ids) {
    if (!root_) root_ = std::make_unique<RadixNode>();
    RadixNode* cur = root_.get();
    size_t pos = 0;
    const size_t n = ids.size();

    while (pos < n) {
        RadixNode* match_child = nullptr;
        size_t match_idx = 0;
        for (size_t i = 0; i < cur->children.size(); ++i) {
            if (!cur->children[i]->edge_ids.empty() && cur->children[i]->edge_ids[0] == ids[pos]) {
                match_child = cur->children[i].get();
                match_idx = i;
                break;
            }
        }
        if (!match_child) {
            auto leaf = std::make_unique<RadixNode>();
            leaf->edge_ids.assign(ids.begin() + (ptrdiff_t)pos, ids.end());
            leaf->depth = n;
            leaf->parent = cur;
            RadixNode* raw = leaf.get();
            cur->children.push_back(std::move(leaf));
            return raw;
        }
        const auto& edge = match_child->edge_ids;
        size_t k = 0;
        const size_t lim = std::min(edge.size(), n - pos);
        while (k < lim && edge[k] == ids[pos + k]) ++k;

        if (k == edge.size()) {
            pos += k;
            cur = match_child;
            continue;
        }
        auto mid = std::make_unique<RadixNode>();
        mid->edge_ids.assign(edge.begin(), edge.begin() + (ptrdiff_t)k);
        mid->depth = cur->depth + k;
        mid->parent = cur;

        std::unique_ptr<RadixNode> old_child = std::move(cur->children[match_idx]);
        old_child->edge_ids.erase(old_child->edge_ids.begin(), old_child->edge_ids.begin() + (ptrdiff_t)k);
        old_child->parent = mid.get();

        RadixNode* mid_raw = mid.get();
        mid->children.push_back(std::move(old_child));
        cur->children[match_idx] = std::move(mid);

        pos += k;
        if (pos == n) return mid_raw;

        auto leaf = std::make_unique<RadixNode>();
        leaf->edge_ids.assign(ids.begin() + (ptrdiff_t)pos, ids.end());
        leaf->depth = n;
        leaf->parent = mid_raw;
        RadixNode* raw = leaf.get();
        mid_raw->children.push_back(std::move(leaf));
        return raw;
    }
    return cur;
}

RadixNode* RadixCache::trie_find_deepest_state(const std::vector<int>& ids, size_t max_depth) const {
    if (!root_) return nullptr;
    RadixNode* cur = root_.get();
    RadixNode* best = nullptr;
    size_t pos = 0;
    const size_t n = std::min(ids.size(), max_depth);

    while (pos < n) {
        RadixNode* next = nullptr;
        for (const auto& ch : cur->children) {
            if (!ch->edge_ids.empty() && ch->edge_ids[0] == ids[pos]) {
                next = ch.get();
                break;
            }
        }
        if (!next) break;
        const auto& edge = next->edge_ids;
        if (pos + edge.size() > n) break;
        if (!std::equal(edge.begin(), edge.end(), ids.begin() + (ptrdiff_t)pos)) break;
        pos += edge.size();
        cur = next;
        if (cur->has_state() && cur->depth <= max_depth) {
            best = cur;
        }
    }
    return best;
}

RadixNode* RadixCache::trie_find_exact_state(const std::vector<int>& ids, size_t exact_depth) const {
    if (exact_depth == 0 || exact_depth > ids.size()) return nullptr;
    RadixNode* n = trie_find_deepest_state(ids, exact_depth);
    return (n && n->depth == exact_depth) ? n : nullptr;
}

void RadixCache::trie_collect_stateful(const RadixNode* n, std::vector<const RadixNode*>& out) const {
    if (!n) return;
    if (n->has_state()) out.push_back(n);
    for (const auto& ch : n->children) trie_collect_stateful(ch.get(), out);
}

void RadixCache::trie_collect_stateful_mut(RadixNode* n, std::vector<RadixNode*>& out) {
    if (!n) return;
    if (n->has_state()) out.push_back(n);
    for (auto& ch : n->children) trie_collect_stateful_mut(ch.get(), out);
}

void RadixCache::trie_prune_empty(RadixNode* n) {
    while (n && n != root_.get()) {
        RadixNode* p = n->parent;
        if (!n->has_state() && n->children.empty()) {
            auto& sibs = p->children;
            for (auto it = sibs.begin(); it != sibs.end(); ++it) {
                if (it->get() == n) { sibs.erase(it); break; }
            }
            n = p;
            continue;
        }
        if (!n->has_state() && n->children.size() == 1) {
            std::unique_ptr<RadixNode> only = std::move(n->children[0]);
            std::vector<int> merged;
            merged.reserve(n->edge_ids.size() + only->edge_ids.size());
            merged.insert(merged.end(), n->edge_ids.begin(), n->edge_ids.end());
            merged.insert(merged.end(), only->edge_ids.begin(), only->edge_ids.end());
            only->edge_ids = std::move(merged);
            only->parent = p;
            for (auto& slot : p->children) {
                if (slot.get() == n) { slot = std::move(only); break; }
            }
            break;
        }
        break;
    }
}

void RadixCache::trie_reconstruct_ids(const RadixNode* n, std::vector<int>& out) {
    std::vector<const RadixNode*> chain;
    for (const RadixNode* cur = n; cur && cur->parent; cur = cur->parent) {
        chain.push_back(cur);
    }
    out.clear();
    out.reserve(n ? n->depth : 0);
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        out.insert(out.end(), (*it)->edge_ids.begin(), (*it)->edge_ids.end());
    }
}

size_t RadixCache::trie_count_nodes(const RadixNode* n) {
    if (!n) return 0;
    size_t c = 1;
    for (const auto& ch : n->children) c += trie_count_nodes(ch.get());
    return c;
}

size_t RadixCache::stateful_node_count() const {
    std::vector<const RadixNode*> v;
    trie_collect_stateful(root_.get(), v);
    return v.size();
}

size_t RadixCache::trie_node_count() const {
    return trie_count_nodes(root_.get());
}

// =================================================================================================
// Tier 3.5 NVMe Spillover (Identity-Checked + Ancestor-Superseding)
// =================================================================================================

void RadixCache::init_disk(const std::string& resolved_dir, const Checkpoint* ck) {
    ck_ = ck;
    has_identity_ = false;
    ck_identity_ = 0;
    disk_entries_.clear();
    disk_used_bytes_ = 0;
    disk_clock_ = 0;
    if (!opts.disk_spillover || resolved_dir.empty()) {
        disk_dir_.clear();
        return;
    }
    disk_dir_ = resolved_dir;
    while (disk_dir_.size() > 1 && disk_dir_.back() == '/') disk_dir_.pop_back();
    if (!mkdir_p(disk_dir_)) {
        fprintf(stderr, "radix: warning: cannot create disk_cache_dir '%s'; disabling NVMe spillover\n",
                disk_dir_.c_str());
        disk_dir_.clear();
        return;
    }
    load_disk_index();
    enforce_disk_budget();
}

u64 RadixCache::ensure_identity() {
    if (!has_identity_ && ck_) {
        ck_identity_ = session_identity(*ck_);
        has_identity_ = true;
    }
    return ck_identity_;
}

std::string RadixCache::entry_path(u64 hash) const {
    char buf[32];
    snprintf(buf, sizeof(buf), "%016llx.ncsess", (unsigned long long)hash);
    return disk_dir_ + "/" + buf;
}

void RadixCache::load_disk_index() {
    disk_entries_.clear();
    disk_used_bytes_ = 0;
    if (disk_dir_.empty()) return;
    std::string idx_path = disk_dir_ + "/index.bin";
    std::ifstream ifs(idx_path, std::ios::binary);
    if (!ifs) return;

    char magic[8] = {};
    u32 count = 0;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!ifs || memcmp(magic, kDiskIndexMagic, 8) != 0 || count > 4096) return;

    const u64 expected_id = ck_ ? ensure_identity() : 0;
    bool dirty = false;
    size_t pruned_incompat = 0;
    for (u32 i = 0; i < count; ++i) {
        u64 hash = 0, last_used = 0, bytes = 0;
        u32 n_tok = 0;
        ifs.read(reinterpret_cast<char*>(&hash), sizeof(hash));
        ifs.read(reinterpret_cast<char*>(&last_used), sizeof(last_used));
        ifs.read(reinterpret_cast<char*>(&bytes), sizeof(bytes));
        ifs.read(reinterpret_cast<char*>(&n_tok), sizeof(n_tok));
        if (!ifs || n_tok == 0 || n_tok > (1u << 22)) { dirty = true; break; }
        std::vector<int> ids(n_tok);
        ifs.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(n_tok * sizeof(int)));
        if (!ifs) { dirty = true; break; }

        struct stat st{};
        std::string p = entry_path(hash);
        if (stat(p.c_str(), &st) != 0 || st.st_size <= 0) {
            dirty = true;
            continue;
        }
        // Validate 1 KB header identity at startup so stale sessions from another model or
        // pre-vision checkpoint are pruned immediately instead of failing during live requests!
        if (ck_) {
            SessionInfo sinfo{};
            std::string perr;
            if (!session_peek(p, &sinfo, &perr) || sinfo.identity != expected_id) {
                (void)unlink(p.c_str());
                dirty = true;
                pruned_incompat++;
                continue;
            }
        }
        DiskRadixEntry e;
        e.prefix_hash = hash;
        e.ids = std::move(ids);
        e.bytes = (u64)st.st_size;
        e.last_used = last_used;
        if (last_used > disk_clock_) disk_clock_ = last_used;
        disk_used_bytes_ += e.bytes;
        disk_entries_.push_back(std::move(e));
    }
    if (pruned_incompat > 0) {
        fprintf(stderr, "radix: pruned %zu incompatible/stale NVMe session files at startup (identity=%016llx)\n",
                pruned_incompat, (unsigned long long)expected_id);
    }

    // Load optional sidecar conv.bin so nvme-msg-continue survives server restarts
    std::ifstream cfs(disk_dir_ + "/conv.bin", std::ios::binary);
    if (cfs) {
        char cmagic[8] = {};
        u32 ccount = 0;
        cfs.read(cmagic, 8);
        cfs.read(reinterpret_cast<char*>(&ccount), sizeof(ccount));
        auto read_str = [&](std::string& s) -> bool {
            u32 len = 0;
            cfs.read(reinterpret_cast<char*>(&len), sizeof(len));
            if (!cfs || len > (32u << 20)) return false;
            s.resize(len);
            if (len > 0) cfs.read(&s[0], (std::streamsize)len);
            return (bool)cfs;
        };
        auto read_calls = [&](std::vector<ToolCall>& calls) -> bool {
            u32 nc = 0;
            cfs.read(reinterpret_cast<char*>(&nc), sizeof(nc));
            if (!cfs || nc > 1024) return false;
            calls.resize(nc);
            for (u32 j = 0; j < nc; ++j) {
                if (!read_str(calls[j].name) || !read_str(calls[j].arguments)) return false;
            }
            return true;
        };
        auto read_parts = [&](std::vector<ContentPart>& parts) -> bool {
            u32 np = 0;
            cfs.read(reinterpret_cast<char*>(&np), sizeof(np));
            if (!cfs || np > 65536) return false;
            parts.resize(np);
            for (u32 j = 0; j < np; ++j) {
                u8 kind = 0;
                cfs.read(reinterpret_cast<char*>(&kind), 1);
                if (!cfs) return false;
                if (kind == (u8)ContentPart::TEXT) {
                    parts[j].kind = ContentPart::TEXT;
                    if (!read_str(parts[j].text)) return false;
                } else if (kind == (u8)ContentPart::IMAGE) {
                    parts[j].kind = ContentPart::IMAGE;
                    if (!read_str(parts[j].mime)) return false;
                    cfs.read(reinterpret_cast<char*>(&parts[j].hash), sizeof(parts[j].hash));
                    if (!cfs) return false;
                } else {
                    return false;
                }
            }
            return true;
        };
        const bool v1 = memcmp(cmagic, "NCRXCNV1", 8) == 0;
        const bool v2 = memcmp(cmagic, "NCRXCNV2", 8) == 0;
        if (cfs && (v1 || v2) && ccount <= 4096) {
            for (u32 i = 0; i < ccount; ++i) {
                u64 hash = 0;
                u32 n_msgs = 0;
                u8 eos_b = 0;
                cfs.read(reinterpret_cast<char*>(&hash), sizeof(hash));
                cfs.read(reinterpret_cast<char*>(&eos_b), 1);
                cfs.read(reinterpret_cast<char*>(&n_msgs), sizeof(n_msgs));
                if (!cfs || n_msgs > 65536) break;
                SavedConv sc;
                sc.eos = (eos_b != 0);
                if (!read_str(sc.effort) || !read_str(sc.tools_json) ||
                    !read_str(sc.content) || !read_str(sc.reasoning) ||
                    !read_calls(sc.calls)) break;
                sc.msgs.resize(n_msgs);
                bool ok = true;
                for (u32 m = 0; m < n_msgs; ++m) {
                    if (!read_str(sc.msgs[m].role) || !read_str(sc.msgs[m].content) ||
                        !read_str(sc.msgs[m].reasoning) || !read_calls(sc.msgs[m].tool_calls)) {
                        ok = false; break;
                    }
                    if (v2 && !read_parts(sc.msgs[m].parts)) {
                        ok = false; break;
                    }
                }
                if (!ok) break;
                for (auto& de : disk_entries_) {
                    if (de.prefix_hash == hash) {
                        de.has_conv = true;
                        de.conv = std::move(sc);
                        break;
                    }
                }
            }
        }
    }

    // Deduplicate plain strict-prefix checkpoints left over from older versions.
    // Conversation snapshots are never removed by prefix deduplication: their tips
    // may later diverge into independent branches.
    size_t deduped = 0;
    for (size_t i = 0; i < disk_entries_.size();) {
        bool superseded = false;
        const auto& ei = disk_entries_[i];
        for (size_t j = 0; j < disk_entries_.size(); ++j) {
            if (i == j) continue;
            const auto& ej = disk_entries_[j];
            if (disk_entry_superseded_by_prefix(ei, ej)) {
                superseded = true;
                break;
            }
        }
        if (superseded) {
            std::string p = entry_path(ei.prefix_hash);
            (void)unlink(p.c_str());
            if (disk_used_bytes_ >= ei.bytes) disk_used_bytes_ -= ei.bytes;
            else disk_used_bytes_ = 0;
            disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)i);
            deduped++;
            dirty = true;
        } else {
            ++i;
        }
    }
    if (deduped > 0) {
        fprintf(stderr, "radix: deduplicated %zu superseded ancestor NVMe cache entries (%.1f MB active)\n",
                deduped, disk_used_mb());
    }
    if (dirty) save_disk_index();
}

void RadixCache::save_disk_index() const {
    if (disk_dir_.empty()) return;
    std::string tmp = disk_dir_ + "/index.bin.tmp";
    std::string dst = disk_dir_ + "/index.bin";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return;
    u32 count = (u32)disk_entries_.size();
    ofs.write(kDiskIndexMagic, 8);
    ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (const auto& e : disk_entries_) {
        u32 n_tok = (u32)e.ids.size();
        ofs.write(reinterpret_cast<const char*>(&e.prefix_hash), sizeof(e.prefix_hash));
        ofs.write(reinterpret_cast<const char*>(&e.last_used), sizeof(e.last_used));
        ofs.write(reinterpret_cast<const char*>(&e.bytes), sizeof(e.bytes));
        ofs.write(reinterpret_cast<const char*>(&n_tok), sizeof(n_tok));
        if (n_tok > 0) {
            ofs.write(reinterpret_cast<const char*>(e.ids.data()), (std::streamsize)(n_tok * sizeof(int)));
        }
    }
    ofs.flush();
    ofs.close();
    if (ofs) {
        (void)rename(tmp.c_str(), dst.c_str());
    } else {
        (void)unlink(tmp.c_str());
    }

    // Persist sidecar conv.bin so nvme-msg-continue restores across server restarts
    std::string ctmp = disk_dir_ + "/conv.bin.tmp";
    std::string cdst = disk_dir_ + "/conv.bin";
    std::ofstream cfs(ctmp, std::ios::binary | std::ios::trunc);
    if (cfs) {
        auto write_str = [&](const std::string& s) {
            u32 len = (u32)s.size();
            cfs.write(reinterpret_cast<const char*>(&len), sizeof(len));
            if (len > 0) cfs.write(s.data(), (std::streamsize)len);
        };
        auto write_calls = [&](const std::vector<ToolCall>& calls) {
            u32 nc = (u32)calls.size();
            cfs.write(reinterpret_cast<const char*>(&nc), sizeof(nc));
            for (const auto& tc : calls) { write_str(tc.name); write_str(tc.arguments); }
        };
        auto write_parts = [&](const std::vector<ContentPart>& parts) {
            u32 np = (u32)parts.size();
            cfs.write(reinterpret_cast<const char*>(&np), sizeof(np));
            for (const auto& p : parts) {
                u8 kind = (u8)p.kind;
                cfs.write(reinterpret_cast<const char*>(&kind), 1);
                if (p.kind == ContentPart::TEXT) {
                    write_str(p.text);
                } else if (p.kind == ContentPart::IMAGE) {
                    // Raw image bytes are deliberately not persisted. The hash and
                    // layout metadata are enough to match the conversation; the
                    // caller encodes images in the new tail after a restore.
                    write_str(p.mime);
                    cfs.write(reinterpret_cast<const char*>(&p.hash), sizeof(p.hash));
                }
            }
        };
        u32 ccount = 0;
        for (const auto& e : disk_entries_) if (e.has_conv && e.conv.eos) ccount++;
        cfs.write("NCRXCNV2", 8);
        cfs.write(reinterpret_cast<const char*>(&ccount), sizeof(ccount));
        for (const auto& e : disk_entries_) {
            if (!e.has_conv || !e.conv.eos) continue;
            u8 eos_b = 1;
            u32 n_msgs = (u32)e.conv.msgs.size();
            cfs.write(reinterpret_cast<const char*>(&e.prefix_hash), sizeof(e.prefix_hash));
            cfs.write(reinterpret_cast<const char*>(&eos_b), 1);
            cfs.write(reinterpret_cast<const char*>(&n_msgs), sizeof(n_msgs));
            write_str(e.conv.effort);
            write_str(e.conv.tools_json);
            write_str(e.conv.content);
            write_str(e.conv.reasoning);
            write_calls(e.conv.calls);
            for (const auto& m : e.conv.msgs) {
                write_str(m.role);
                write_str(m.content);
                write_str(m.reasoning);
                write_calls(m.tool_calls);
                write_parts(m.parts);
            }
        }
        cfs.flush();
        cfs.close();
        if (cfs) (void)rename(ctmp.c_str(), cdst.c_str());
        else (void)unlink(ctmp.c_str());
    }
}

void RadixCache::enforce_disk_budget(std::optional<u64> protect_hash) {
    if (disk_dir_.empty()) return;
    const u64 max_bytes = (opts.disk_cache_max_gb > 0.0)
                              ? (u64)(opts.disk_cache_max_gb * 1024.0 * 1024.0 * 1024.0)
                              : 0ull;
    if (max_bytes == 0) return;
    bool changed = false;
    while (disk_used_bytes_ > max_bytes && !disk_entries_.empty()) {
        size_t oldest = disk_entries_.size();
        for (size_t i = 0; i < disk_entries_.size(); ++i) {
            if (protect_hash && disk_entries_[i].prefix_hash == *protect_hash) continue;
            if (oldest == disk_entries_.size() ||
                disk_entries_[i].last_used < disk_entries_[oldest].last_used) oldest = i;
        }
        // The entry currently being restored must survive even if the cache is over budget.
        if (oldest == disk_entries_.size()) break;
        std::string p = entry_path(disk_entries_[oldest].prefix_hash);
        (void)unlink(p.c_str());
        if (disk_used_bytes_ >= disk_entries_[oldest].bytes) disk_used_bytes_ -= disk_entries_[oldest].bytes;
        else disk_used_bytes_ = 0;
        disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)oldest);
        changed = true;
    }
    if (changed) save_disk_index();
}

bool RadixCache::spill_live_to_disk(Engine& eng, std::string* note_out, bool force,
                                    std::optional<u64> protect_hash) {
    if (!opts.enabled || !opts.disk_spillover || disk_dir_.empty() || !ck_) return false;
    if (kv_ids.empty() || (int)kv_ids.size() != eng.pos()) return false;
    if (!force && (int)kv_ids.size() < std::max(1, opts.disk_min_tokens)) return false;

    const u64 hash = hash_token_ids(kv_ids);
    if (protect_hash && hash == *protect_hash) {
        for (const auto& e : disk_entries_) {
            if (e.prefix_hash == hash && e.ids != kv_ids) {
                if (note_out) *note_out = "nvme-radix spill skipped: protected hash collision";
                return false;
            }
        }
    }
    DiskRadixEntry current;
    current.prefix_hash = hash;
    current.ids = kv_ids;
    current.has_conv = last_conv.eos;
    current.conv = last_conv;

    for (auto& e : disk_entries_) {
        if (e.prefix_hash == hash && e.ids == kv_ids) {
            e.last_used = ++disk_clock_;
            if (last_conv.eos) {
                e.has_conv = true;
                e.conv = last_conv;
            }
            save_disk_index();
            return true;
        }
        // Skip spilling a strict prefix of an already-cached longer branch on disk
        // unless this is a distinct conversation that needs its own snapshot.
        if (disk_entry_superseded_by_prefix(current, e)) {
            return false;
        }
    }

    SessionMeta meta;
    meta.pos = eng.pos();
    meta.tokens.assign(kv_ids.begin(), kv_ids.end());
    SessionSaveOpts sopt;
    sopt.durable = false;     // cache file: atomic .tmp -> rename, no fsync latency stall
    sopt.unbuffered = true;   // O_DIRECT: never pollutes OS page cache
    SessionStats sst{};
    std::string err;
    std::string path = entry_path(hash);
    if (!session_save(path, ensure_identity(), meta, eng.gdp_cores(), eng.attn_cores(), &err, sopt, &sst)) {
        if (note_out) *note_out = "nvme-radix spill skipped: " + err;
        return false;
    }

    // Supersede exact hash collisions and shorter *plain* prefix checkpoints. Conversation
    // snapshots are retained because a later follow-up can diverge at their tip. The entry
    // currently being restored is protected from both supersession and LRU eviction.
    size_t superseded = 0;
    for (size_t i = 0; i < disk_entries_.size();) {
        const auto& e = disk_entries_[i];
        const bool protected_entry = protect_hash && e.prefix_hash == *protect_hash;
        bool drop = (e.prefix_hash == hash && !protected_entry);
        if (!drop && !protected_entry && disk_entry_superseded_by_prefix(e, current)) {
            drop = true;
        }
        if (drop) {
            if (e.prefix_hash != hash) {
                std::string old_p = entry_path(e.prefix_hash);
                (void)unlink(old_p.c_str());
                superseded++;
            }
            if (disk_used_bytes_ >= e.bytes) disk_used_bytes_ -= e.bytes;
            else disk_used_bytes_ = 0;
            disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)i);
        } else {
            ++i;
        }
    }

    DiskRadixEntry ne;
    ne.prefix_hash = hash;
    ne.ids = kv_ids;
    ne.bytes = sst.file_bytes;
    ne.last_used = ++disk_clock_;
    if (last_conv.eos) {
        ne.has_conv = true;
        ne.conv = last_conv;
    }
    disk_used_bytes_ += ne.bytes;
    disk_entries_.push_back(std::move(ne));
    enforce_disk_budget(protect_hash);
    save_disk_index();

    if (note_out) {
        char buf[192];
        snprintf(buf, sizeof(buf), "nvme-radix spilled %zu tok (%.1f MB in %.0f ms, %s%s)",
                 kv_ids.size(), (double)sst.file_bytes / 1048576.0, sst.sec * 1000.0,
                 sst.unbuffered ? "O_DIRECT" : "buffered",
                 superseded > 0 ? ", superseded old snapshot" : "");
        *note_out = buf;
    }
    return true;
}

bool RadixCache::restore_disk_entry(Engine& eng, DFlash2Gen* dflash, u64 target_hash,
                                    bool restore_conv_tail, const Tekken* tok, int eos_id,
                                    const std::vector<ChatMessage>* msgs,
                                    std::vector<int>* ids_out, size_t* common_out,
                                    const RadixTailRenderer& tail_renderer) {
    auto find_entry = [&](u64 hash) {
        for (size_t i = 0; i < disk_entries_.size(); ++i)
            if (disk_entries_[i].prefix_hash == hash) return (int)i;
        return -1;
    };
    int idx = find_entry(target_hash);
    if (idx < 0) return false;

    if (!kv_ids.empty() && (int)kv_ids.size() == eng.pos() &&
        ((int)kv_ids.size() >= opts.disk_min_tokens || last_conv.eos)) {
        // A completed chat must survive a switch even when it is shorter than the idle-spill threshold.
        // Protect the requested entry from supersession and LRU eviction during this spill.
        spill_live_to_disk(eng, nullptr, last_conv.eos, target_hash);
    }
    // Spilling may append or erase other entries, so look the target up again.
    idx = find_entry(target_hash);
    if (idx < 0) return false;

    SessionLoadOpts lopt;
    lopt.unbuffered = true;
    lopt.verify_first = true;
    lopt.vocab = eng.cfg().vocab;
    SessionMeta meta;
    SessionStats lst{};
    std::string err;
    const int ho0 = eng.kv_stats().handovers;
    std::string p = entry_path(target_hash);
    if (session_load(p, ensure_identity(), eng.gdp_cores(), eng.attn_cores(), &meta, &err, lopt, &lst)) {
        eng.restore_pos(meta.pos);
        if (dflash) dflash->reset();
        if (eng.kv_stats().handovers == ho0) eng.regrow_slab();
        kv_ids = disk_entries_[(size_t)idx].ids;
        recent_convs_.clear();
        // The live sequence now belongs to the restored conversation, not to the one that
        // was spilled above. Keep its message metadata in sync for the next switch.
        if (restore_conv_tail && disk_entries_[(size_t)idx].has_conv)
            last_conv = disk_entries_[(size_t)idx].conv;
        else
            last_conv = SavedConv{};
        const size_t first_tail = disk_entries_[(size_t)idx].has_conv
                                      ? (disk_entries_[(size_t)idx].conv.msgs.size() + 1)
                                      : 0;
        disk_entries_[(size_t)idx].last_used = ++disk_clock_;
        disk_hits_++;
        save_disk_index();
        save_checkpoint(eng, "nvme-" + std::to_string(turn_seq));
        if (restore_conv_tail && tok && msgs && ids_out && common_out) {
            *ids_out = kv_ids;
            ids_out->push_back(eos_id);
            if (tail_renderer) tail_renderer(first_tail, *ids_out);
            else render_messages_tail(*tok, *msgs, first_tail, *ids_out);
            *common_out = kv_ids.size();
        } else if (common_out) {
            *common_out = kv_ids.size();
        }
        last_conv.eos = false;
        fprintf(stderr, "radix: nvme restored %zu tok (%.1f MB in %.0f ms, %s)\n",
                kv_ids.size(), (double)lst.file_bytes / 1048576.0, lst.sec * 1000.0,
                lst.unbuffered ? "O_DIRECT" : "buffered");
        return true;
    }

    // Unlink corrupt/incompatible NVMe file.
    // CRITICAL: with verify_first=true, session_load leaves GPU cores 100% untouched on header/identity/CRC
    // errors; only reset the live sequence if session_load explicitly reports that GPU state was reset.
    // RAM checkpoints remain reusable and are not discarded by this recovery path.
    fprintf(stderr, "radix: nvme load failed (%s) — removing entry %016llx\n",
            err.c_str(), (unsigned long long)target_hash);
    (void)unlink(p.c_str());
    if (disk_used_bytes_ >= disk_entries_[(size_t)idx].bytes)
        disk_used_bytes_ -= disk_entries_[(size_t)idx].bytes;
    else
        disk_used_bytes_ = 0;
    disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)idx);
    save_disk_index();
    if (err.find("the model state was reset") != std::string::npos) {
        reset_live(&eng, dflash);
    }
    return false;
}

// =================================================================================================
// RAM Checkpoint Eviction (Smart Chain/LRU — NEVER evicts "root" or the newest turn tips!)
// =================================================================================================

static void trie_compact_children(RadixNode* cur) {
    if (!cur) return;
    size_t i = 0;
    while (i < cur->children.size()) {
        RadixNode* ch = cur->children[i].get();
        trie_compact_children(ch);
        if (!ch->has_state() && ch->children.empty()) {
            cur->children.erase(cur->children.begin() + (ptrdiff_t)i);
            continue;
        }
        if (!ch->has_state() && ch->children.size() == 1) {
            std::unique_ptr<RadixNode> only = std::move(ch->children[0]);
            std::vector<int> merged;
            merged.reserve(ch->edge_ids.size() + only->edge_ids.size());
            merged.insert(merged.end(), ch->edge_ids.begin(), ch->edge_ids.end());
            merged.insert(merged.end(), only->edge_ids.begin(), only->edge_ids.end());
            only->edge_ids = std::move(merged);
            only->parent = cur;
            cur->children[i] = std::move(only);
            continue;
        }
        ++i;
    }
}

size_t RadixCache::evict_ram_checkpoints(size_t keep_count, bool keep_root_only) {
    size_t evicted = 0;
    std::vector<RadixNode*> nodes;
    trie_collect_stateful_mut(root_.get(), nodes);

    if (keep_root_only) {
        for (RadixNode* n : nodes) {
            if (n->label != "root") {
                n->state.clear();
                n->state.shrink_to_fit();
                evicted++;
            }
        }
        trie_compact_children(root_.get());
        return evicted;
    }

    while (nodes.size() > keep_count) {
        // Protect the top-3 most recently created/used checkpoints so 1-3 turn rewinds ALWAYS hit!
        // Previously, preferring `children.empty()` evicted the NEWEST tip on a linear chain (LIFO bug!).
        // Now: evict old non-root single-child chain nodes first (LRU), then old abandoned leaves (LRU),
        // then branch forks (LRU), keeping "root" and the 3 freshest checkpoints safe!
        std::vector<u64> recent_ts;
        recent_ts.reserve(nodes.size());
        for (RadixNode* n : nodes) recent_ts.push_back(n->last_used);
        std::sort(recent_ts.begin(), recent_ts.end(), std::greater<u64>());
        const size_t protect_recent = (nodes.size() > 4 && keep_count >= 4) ? 3 : (nodes.size() > 2 ? 1 : 0);
        const u64 recent_cutoff = protect_recent > 0 ? recent_ts[protect_recent - 1] : UINT64_MAX;

        auto evict_tier = [&](RadixNode* n) -> int {
            if (n->label == "root" && nodes.size() > 1) return 100; // never evict root while others exist
            const bool is_recent = (protect_recent > 0 && n->last_used >= recent_cutoff);
            if (is_recent) return 50;                                // protect latest 1-3 turns
            if (n->children.size() == 1) return 0;                   // best victim: old linear-chain middle node
            if (n->children.empty()) return 1;                       // next victim: old abandoned branch tip
            return 2;                                                // last victim: shared branch fork
        };

        RadixNode* victim = nullptr;
        size_t victim_idx = 0;
        int victim_tier = 999;
        for (size_t i = 0; i < nodes.size(); ++i) {
            RadixNode* n = nodes[i];
            int t = evict_tier(n);
            if (!victim || t < victim_tier || (t == victim_tier && n->last_used < victim->last_used)) {
                victim = n;
                victim_idx = i;
                victim_tier = t;
            }
        }
        if (!victim) break;
        victim->state.clear();
        victim->state.shrink_to_fit();
        nodes.erase(nodes.begin() + (ptrdiff_t)victim_idx);
        evicted++;
    }
    if (evicted > 0) trie_compact_children(root_.get());
    return evicted;
}

void RadixCache::clear(Engine* eng, DFlash2Gen* dflash) {
    reset_live(eng, dflash);
    root_ = std::make_unique<RadixNode>();
}

void RadixCache::reset_live(Engine* eng, DFlash2Gen* dflash) {
    if (eng) eng->reset();
    if (dflash) dflash->reset();
    kv_ids.clear();
    recent_convs_.clear();
    last_conv = SavedConv{};
}

bool RadixCache::spill_completed_live(Engine& eng, std::optional<u64> protect_hash, std::string* note_out) {
    if (!last_conv.eos || kv_ids.empty() || (int)kv_ids.size() != eng.pos()) return false;
    return spill_live_to_disk(eng, note_out, true, protect_hash);
}

void RadixCache::cold_reset(Engine& eng, DFlash2Gen* dflash) {
    // A completed chat is cacheable regardless of its length. Longer raw sequences
    // retain the old threshold for background-style spills.
    if (opts.disk_spillover && !disk_dir_.empty() && !kv_ids.empty() &&
        (int)kv_ids.size() == eng.pos() &&
        ((int)kv_ids.size() >= opts.disk_min_tokens || last_conv.eos)) {
        std::string note;
        if (spill_live_to_disk(eng, &note, last_conv.eos) && !note.empty())
            fprintf(stderr, "radix: %s\n", note.c_str());
    }
    reset_live(&eng, dflash);
}

bool RadixCache::extends_last_conv(const Engine& eng, const std::vector<ChatMessage>& msgs,
                                   const std::string& effort, const std::string& tools_json) const {
    if (!opts.enabled || !opts.msg_continue) return false;
    if (kv_ids.empty() || (int)kv_ids.size() != eng.pos()) return false;
    return conv_matches_prefix(last_conv, msgs, effort, tools_json);
}

void RadixCache::save_checkpoint(Engine& eng, const std::string& preferred_label) {
    if (!opts.enabled || opts.max_checkpoints <= 0) return;
    if ((int)kv_ids.size() < opts.min_checkpoint_tokens || (int)kv_ids.size() != eng.pos()) return;

    RadixNode* deepest = trie_find_deepest_state(kv_ids, kv_ids.size());
    if (deepest) {
        if (deepest->depth == kv_ids.size()) {
            deepest->last_used = ++ckpt_clock;
            if (!preferred_label.empty() && preferred_label == "root") deepest->label = "root";
            return;
        }
        // Always allow saving right before generation (or explicit "root"), only throttle closely-spaced duplicates
        if (preferred_label != "root" &&
            kv_ids.size() < deepest->depth + (size_t)std::max(1, opts.checkpoint_stride)) {
            return;
        }
    }

    if ((int)stateful_node_count() >= opts.max_checkpoints) {
        evict_ram_checkpoints((size_t)(opts.max_checkpoints - 1), false);
    }

    const bool first_ckpt = (stateful_node_count() == 0);
    RadixNode* node = trie_insert_path(kv_ids);
    eng.state_save(node->state);
    node->hits = 0;
    node->last_used = ++ckpt_clock;
    if (!preferred_label.empty()) {
        node->label = preferred_label;
    } else if (first_ckpt) {
        node->label = "root";
    } else {
        node->label = "turn-" + std::to_string(turn_seq);
    }
}

size_t RadixCache::resolve_prefix_ids(Engine& eng, DFlash2Gen* dflash,
                                      const std::vector<int>& ids, bool reuse_kv,
                                      std::string& mode_out) {
    if (!reuse_kv || !opts.enabled) {
        // A raw completion can be the next request after a chat. Preserve that chat
        // before invalidating its live sequence, but keep the reusable RAM trie.
        spill_completed_live(eng);
        reset_live(&eng, dflash);
        mode_out = "cold-reset";
        last_mode = mode_out;
        return 0;
    }
    if (ids.empty()) {
        cold_reset(eng, dflash);
        mode_out = "cold-reset";
        last_mode = mode_out;
        return 0;
    }

    // 1. Compute live attention KV prefix match
    size_t live_common = 0;
    const bool live_valid = (!kv_ids.empty() && (int)kv_ids.size() == eng.pos());
    if (live_valid) {
        const size_t lim = std::min(kv_ids.size(), ids.size());
        while (live_common < lim && kv_ids[live_common] == ids[live_common]) live_common++;
        if (live_common == ids.size()) live_common = ids.size() - 1;
        // Tier 2: exact live prefix (live KV is a strict prefix of incoming prompt)
        if (live_common > 0 && live_common == kv_ids.size()) {
            // The following prefill extends this live sequence. Save a completed
            // chat before that happens, even when it is shorter than the idle threshold.
            spill_completed_live(eng);
            mode_out = "exact-prefix";
            last_mode = mode_out;
            return live_common;
        }
    }

    // 2. Find best live RAM Radix Trie node along live_common
    const size_t max_rewind = std::min(live_common, ids.size() > 0 ? ids.size() - 1 : 0);
    RadixNode* best_ram = (max_rewind > 0) ? trie_find_deepest_state(ids, max_rewind) : nullptr;
    const size_t best_ram_depth = best_ram ? best_ram->depth : 0;

    // 3. Find best NVMe token-ID prefix match (Tier 3.5) — only beats RAM if strictly deeper!
    int best_disk = -1;
    size_t best_dlen = 0;
    if (opts.disk_spillover && !disk_dir_.empty() && !disk_entries_.empty() && ck_) {
        for (size_t i = 0; i < disk_entries_.size(); ++i) {
            const auto& de = disk_entries_[i];
            size_t dlen = de.ids.size();
            if (dlen > best_ram_depth && dlen < ids.size() &&
                dlen <= (size_t)eng.options().max_ctx && dlen > best_dlen) {
                if (std::equal(de.ids.begin(), de.ids.end(), ids.begin())) {
                    best_dlen = dlen;
                    best_disk = (int)i;
                }
            }
        }
    }

    if (best_disk >= 0) {
        const u64 target_hash = disk_entries_[(size_t)best_disk].prefix_hash;
        size_t restored = 0;
        if (restore_disk_entry(eng, dflash, target_hash, false, nullptr, 0, nullptr, nullptr, &restored)) {
            mode_out = "nvme-radix";
            last_mode = mode_out;
            return restored;
        }
        // Re-check RAM node validity in case restore_disk_entry left GPU state untouched (the common verify_first case!)
        best_ram = (max_rewind > 0 && !kv_ids.empty() && (int)kv_ids.size() == eng.pos())
                       ? trie_find_deepest_state(ids, max_rewind)
                       : nullptr;
    }

    // Tier 3: Multi-Branch RAM Radix Trie rewind
    if (best_ram) {
        if (last_conv.eos) {
            spill_completed_live(eng);
        } else if (opts.disk_spillover && !disk_dir_.empty() &&
                   (int)kv_ids.size() >= opts.disk_min_tokens &&
                   kv_ids.size() > best_ram->depth + (size_t)opts.checkpoint_stride) {
            spill_live_to_disk(eng);
        }
        eng.rewind(best_ram->state, (int)best_ram->depth);
        if (dflash) dflash->rewind((int)best_ram->depth);
        trie_reconstruct_ids(best_ram, kv_ids);
        // Trim recent_convs_ deeper than the rewind point
        while (!recent_convs_.empty() && recent_convs_.back().pre_gen_pos > best_ram->depth) {
            recent_convs_.pop_back();
        }
        best_ram->hits++;
        best_ram->last_used = ++ckpt_clock;
        mode_out = "radix-rewind";
        last_mode = mode_out;
        return best_ram->depth;
    }

    // Tier 4: cold reset. This preserves the RAM trie and spills a completed chat
    // before discarding the live sequence, including short chats.
    cold_reset(eng, dflash);
    mode_out = "cold-reset";
    last_mode = mode_out;
    return 0;
}

std::vector<int> RadixCache::resolve_chat(Engine& eng, DFlash2Gen* dflash, const Tekken& tok, int eos_id,
                                          const std::vector<ChatMessage>& msgs, const std::string& effort,
                                          const std::string& tools_json, size_t& common_out,
                                          std::string& mode_out) {
    turn_seq++;
    last_miss_reason_.clear();
    std::vector<int> ids;

    // Tier 1: Live message-level continuation (0 ms, 100% cached)
    if (opts.enabled && opts.msg_continue && !kv_ids.empty() && (int)kv_ids.size() == eng.pos()) {
        std::string miss_why;
        if (conv_matches_prefix(last_conv, msgs, effort, tools_json, &miss_why)) {
            ids = kv_ids;
            ids.push_back(eos_id);
            render_messages_tail(tok, msgs, last_conv.msgs.size() + 1, ids);
            common_out = kv_ids.size();
            mode_out = "msg-continue";
            last_mode = mode_out;
            last_conv.eos = false;
            return ids;
        }
        if (last_conv.eos) last_miss_reason_ = std::move(miss_why);
    }

    // Tier 1.25: Live Turn-Level Radix Rewind!
    // Handles unknown-tool-name rewrites by harnesses (e.g. websearch->web), assistant edits,
    // or multi-turn retries WITHOUT losing earlier [THINK] alignment or cold-resetting 130K+ tokens!
    if (opts.enabled && opts.msg_continue && !kv_ids.empty() && (int)kv_ids.size() == eng.pos() &&
        !recent_convs_.empty()) {
        for (size_t ri = recent_convs_.size(); ri-- > 0;) {
            const SavedConv& sc = recent_convs_[ri];
            if (sc.pre_gen_pos == 0 || sc.pre_gen_pos > kv_ids.size()) continue;
            if (effort != sc.effort || normalize_tools_json(tools_json) != normalize_tools_json(sc.tools_json)) continue;
            if (msgs.size() <= sc.msgs.size()) continue;
            if (!same_message_prefix(sc.msgs, msgs, sc.msgs.size())) continue;
            RadixNode* anchor = trie_find_exact_state(kv_ids, sc.pre_gen_pos);
            if (!anchor) continue;

            std::vector<int> anchor_ids;
            trie_reconstruct_ids(anchor, anchor_ids);
            std::vector<int> candidate_ids = anchor_ids;
            render_messages_tail(tok, msgs, sc.msgs.size(), candidate_ids);
            if (candidate_ids.size() <= anchor_ids.size()) continue;

            // This rewind discards the current tail. Preserve a completed chat before
            // rewinding, just as in the general RAM-rewind path below.
            spill_completed_live(eng);
            // Rewind ONLY to the pre-generation checkpoint of turn `ri`, preserving all earlier KV & [THINK]!
            eng.rewind(anchor->state, (int)anchor->depth);
            if (dflash) dflash->rewind((int)anchor->depth);
            kv_ids = std::move(anchor_ids);
            anchor->hits++;
            anchor->last_used = ++ckpt_clock;

            recent_convs_.resize(ri);
            common_out = kv_ids.size();
            mode_out = "radix-turn-rewind";
            last_mode = mode_out;
            last_conv.eos = false;
            if (!last_miss_reason_.empty()) {
                fprintf(stderr, "radix: msg-continue miss (%s) -> radix-turn-rewind %zu/%zu tok\n",
                        last_miss_reason_.c_str(), common_out, candidate_ids.size());
            }
            return candidate_ids;
        }
    }

    // Build full token-ID prompt so we can compare live RAM Trie depth vs NVMe depth fairly!
    ids = build_prompt(tok, msgs, effort, tools_json);

    // Compute best live RAM match depth (Tier 2 exact-prefix or Tier 3 radix-rewind)
    size_t best_live_depth = 0;
    if (opts.enabled && !kv_ids.empty() && (int)kv_ids.size() == eng.pos()) {
        size_t lcp = 0;
        const size_t lim = std::min(kv_ids.size(), ids.size());
        while (lcp < lim && kv_ids[lcp] == ids[lcp]) lcp++;
        if (lcp == ids.size()) lcp = ids.size() > 0 ? ids.size() - 1 : 0;
        if (lcp > 0 && lcp == kv_ids.size()) {
            best_live_depth = lcp;
        } else if (lcp > 0) {
            if (RadixNode* best_ram = trie_find_deepest_state(ids, lcp)) {
                best_live_depth = best_ram->depth;
            }
        }
    }

    // Tier 1.5: NVMe message-level continuation — ONLY use if strictly deeper than live RAM Trie!
    // (Prevents a shorter/older disk snapshot from ever overriding a deeper live RAM checkpoint.)
    if (opts.enabled && opts.msg_continue && opts.disk_spillover && !disk_dir_.empty() &&
        !disk_entries_.empty() && ck_) {
        int best_disk = -1;
        size_t best_dlen = best_live_depth;
        for (size_t i = 0; i < disk_entries_.size(); ++i) {
            const auto& de = disk_entries_[i];
            if (!de.has_conv || de.ids.empty() || de.ids.size() > (size_t)eng.options().max_ctx) continue;
            if (de.ids.size() > best_dlen && conv_matches_prefix(de.conv, msgs, effort, tools_json)) {
                best_dlen = de.ids.size();
                best_disk = (int)i;
            }
        }
        if (best_disk >= 0) {
            const u64 target_hash = disk_entries_[(size_t)best_disk].prefix_hash;
            std::vector<int> nvme_ids;
            size_t nvme_common = 0;
            if (restore_disk_entry(eng, dflash, target_hash, true, &tok, eos_id, &msgs, &nvme_ids, &nvme_common)) {
                common_out = nvme_common;
                mode_out = "nvme-msg-continue";
                last_mode = mode_out;
                last_conv.eos = false;
                return nvme_ids;
            }
            // If restore_disk_entry failed cleanly (verify_first), fall through to RAM Trie intact!
        }
    }

    common_out = resolve_prefix_ids(eng, dflash, ids, true, mode_out);
    if (!last_miss_reason_.empty()) {
        fprintf(stderr, "radix: msg-continue miss (%s) -> %s %zu/%zu tok\n",
                last_miss_reason_.c_str(), mode_out.c_str(), common_out, ids.size());
    }
    last_conv.eos = false;
    return ids;
}

bool RadixCache::resolve_mm_chat(Engine& eng, DFlash2Gen* dflash, const Tekken& tok, int eos_id,
                                 const std::vector<ChatMessage>& msgs, const std::string& effort,
                                 const std::string& tools_json, std::vector<int>& ids_out,
                                 size_t& common_out, std::string& mode_out,
                                 const RadixTailRenderer& render_tail) {
    turn_seq++;
    last_miss_reason_.clear();
    if (!opts.enabled || !opts.msg_continue || !render_tail ||
        !opts.disk_spillover || disk_dir_.empty() || !ck_) return false;

    int best = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < disk_entries_.size(); ++i) {
        const auto& de = disk_entries_[i];
        if (!de.has_conv || de.ids.empty() || de.ids.size() > (size_t)eng.options().max_ctx) continue;
        if (de.ids.size() > best_len && conv_matches_prefix(de.conv, msgs, effort, tools_json)) {
            best_len = de.ids.size();
            best = (int)i;
        }
    }
    if (best < 0) return false;

    std::vector<int> restored_ids;
    size_t restored_common = 0;
    if (!restore_disk_entry(eng, dflash, disk_entries_[(size_t)best].prefix_hash,
                            true, &tok, eos_id, &msgs, &restored_ids, &restored_common, render_tail))
        return false;

    ids_out = std::move(restored_ids);
    common_out = restored_common;
    mode_out = "nvme-msg-continue";
    last_mode = mode_out;
    last_conv.eos = false;
    return true;
}

void RadixCache::record_turn(const Engine& eng, const std::vector<ChatMessage>& msgs,
                             const std::string& effort, const std::string& tools_json,
                             const std::string& content, const std::string& reasoning,
                             const std::vector<ToolCall>& calls, bool hit_eos,
                             size_t pre_gen_pos) {
    if (hit_eos && (int)kv_ids.size() == eng.pos()) {
        SavedConv sc;
        sc.msgs = msgs;
        for (auto& m : sc.msgs)
            for (auto& p : m.parts)
                if (p.kind == ContentPart::IMAGE) { p.image.clear(); p.image.shrink_to_fit(); }
        sc.effort = effort;
        sc.tools_json = normalize_tools_json(tools_json);
        sc.content = content;
        sc.reasoning = reasoning;
        sc.calls = calls;
        sc.pre_gen_pos = pre_gen_pos;
        sc.eos = true;
        last_conv = sc;

        if (pre_gen_pos > 0 && !chat_has_images(msgs)) {
            while (!recent_convs_.empty() && recent_convs_.back().pre_gen_pos >= pre_gen_pos) {
                recent_convs_.pop_back();
            }
            recent_convs_.push_back(std::move(sc));
            constexpr size_t kMaxRecentConvs = 8;
            if (recent_convs_.size() > kMaxRecentConvs) {
                recent_convs_.erase(recent_convs_.begin());
            }
        }
    }
}

std::vector<RadixCkptInfo> RadixCache::snapshot() const {
    std::vector<const RadixNode*> nodes;
    trie_collect_stateful(root_.get(), nodes);
    std::sort(nodes.begin(), nodes.end(), [](const RadixNode* a, const RadixNode* b) {
        return a->depth < b->depth;
    });
    std::vector<RadixCkptInfo> out;
    out.reserve(nodes.size());
    for (const RadixNode* n : nodes) {
        RadixCkptInfo ci;
        ci.pos = (int)n->depth;
        ci.hits = n->hits;
        ci.label = n->label;
        ci.mb = (double)(n->state.size() * sizeof(f32)) / (1024.0 * 1024.0);
        out.push_back(std::move(ci));
    }
    return out;
}

} // namespace nc
