#include "../native/peer_index_pressure.h"
#include <cassert>
#include <cstddef>
#include <set>

struct Mirror { int *data; size_t capacity; };
struct Cache {
    bool active;
    int peer;
    Mirror *current;
    Mirror mirrors[2];
    int *stage;
    size_t stage_capacity;
};

int main() {
    // get-device, select-peer, each of three frees, restore, and success
    for (int fail = 0; fail <= 6; ++fail) {
        int allocations[3]{};
        Cache cache{false, 1, nullptr, {{allocations, 32}, {allocations + 1, 64}}, allocations + 2, 128};
        std::set<int *> submitted;
        int call = 0, last_device = -1, fault = fail;
        auto code = [&] { return (call++ == fault) ? 17 : 0; };
        auto get = [&](int *out) { *out = 0; return code(); };
        auto select = [&](int dev) { last_device = dev; return code(); };
        auto release = [&](int *p) { assert(submitted.insert(p).second); return code(); };
        cache.active = true;
        assert(trim_idle_index(cache, 99, get, select, release) == 99 && call == 0);
        cache.active = false;
        int status = trim_idle_index(cache, 99, get, select, release);
        assert(status == (fail == 6 ? 0 : 17));
        if (fail > 0) assert(last_device == 0);
        if (fail <= 1) assert(submitted.empty());
        for (auto &m : cache.mirrors) assert(m.data || m.capacity == 0);
        assert(cache.stage || cache.stage_capacity == 0);
        // Remaining allocations are still owned; an ambiguous free is never repeated.
        fault = -1;
        assert(trim_idle_index(cache, 99, get, select, release) == 0);
        assert(submitted.size() == 3 && !cache.stage && cache.stage_capacity == 0);
    }
}
