#pragma once

// Scratch opt-in separates cache budgeting from physical free memory. Preserve
// the historic estimate for both callers when only slot allocation is enabled.
constexpr bool count_slot_slack(bool scratch_async, bool slots_async,
                                bool cache_budget, bool legacy_count_slack) {
    return slots_async && (scratch_async ? cache_budget : legacy_count_slack);
}

// The all-device fence precedes this sequence. Draining pending ordinary frees
// matters even when the final evictable slot is the only source of headroom.
template<typename Drain, typename Trim, typename Measure>
int release_pool_pressure(bool scratch_async, Drain drain, Trim trim, Measure measure) {
    int status = scratch_async ? drain() : 0;
    if (status == 0) status = trim();
    if (status == 0) status = measure();
    return status;
}
