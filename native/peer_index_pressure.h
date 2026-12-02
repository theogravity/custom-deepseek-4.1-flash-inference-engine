#pragma once
#include <utility>

// Idle peer indices keep their event link. Release just their device storage.
// CUDA can return an earlier asynchronous error from a free, so never submit
// the same pointer twice, even if the status of that free is ambiguous.
template<class Cache, class GetDevice, class SetDevice, class Free>
int trim_idle_index(Cache &cache, int busy, GetDevice get_device, SetDevice select, Free release) {
    if (cache.active) return busy;
    int previous;
    int status = get_device(&previous);
    if (status) return status;
    status = select(cache.peer);
    if (!status) {
        cache.current = nullptr;
        for (auto &mirror : cache.mirrors) {
            auto old = std::exchange(mirror, {});
            if (old.data && (status = release(old.data)) != 0) break;
        }
        if (!status && cache.stage) {
            auto *stage = std::exchange(cache.stage, nullptr);
            cache.stage_capacity = 0;
            status = release(stage);
        }
    }
    int restored = select(previous);
    return status ? status : restored;
}
