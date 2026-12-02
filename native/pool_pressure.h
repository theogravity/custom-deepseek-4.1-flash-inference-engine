#pragma once

enum class PoolSlack { Default, Off, On };
constexpr PoolSlack pool_slack_setting(const char *value) {
    if (value && value[0] == '0' && value[1] == '\0') return PoolSlack::Off;
    // Keep the legacy enable rule for nonasync callers.
    return value && value[0] == '1' ? PoolSlack::On : PoolSlack::Default;
}

// Pooled scratch can use slack even if the expert cache budgets only physical bytes.
constexpr bool count_slot_slack(bool scratch_async, bool slots_async,
                                bool cache_budget, PoolSlack setting, bool transient = false) {
    if (scratch_async && transient) return true;
    if (!slots_async) return false;
    if (scratch_async) return cache_budget && setting != PoolSlack::Off;
    return setting == PoolSlack::On;
}

// The all-device fence precedes this sequence. Draining pending ordinary frees
// matters even when the final evictable slot is the only source of headroom.
template<typename Drain, typename Trim, typename Measure>
int release_pool_pressure(bool has_pool, Drain drain, Trim trim, Measure measure) {
    int status = drain();
    if (status == 0 && has_pool) status = trim();
    if (status == 0) status = measure();
    return status;
}
