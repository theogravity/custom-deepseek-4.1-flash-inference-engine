// Run with c++ -std=c++17 tests/pool_pressure.cpp -o /tmp/test && /tmp/test
#include "../native/pool_pressure.h"
#include <cassert>
#include <initializer_list>

int main() {
    static_assert(pool_slack_setting(nullptr) == PoolSlack::Default);
    static_assert(pool_slack_setting("") == PoolSlack::Default);
    static_assert(pool_slack_setting("0") == PoolSlack::Off);
    static_assert(pool_slack_setting("00") == PoolSlack::Default);
    static_assert(pool_slack_setting("1") == PoolSlack::On);
    for (bool scratch : {false, true}) {
        for (bool slots : {false, true}) {
            for (auto setting : {PoolSlack::Default, PoolSlack::Off, PoolSlack::On}) {
                const bool legacy = slots && setting == PoolSlack::On;
                assert(count_slot_slack(scratch, slots, false, setting) == (!scratch && legacy));
                assert(count_slot_slack(scratch, slots, false, setting, true) == (scratch || legacy));
                assert(count_slot_slack(scratch, slots, true, setting) ==
                       (scratch ? slots && setting != PoolSlack::Off : legacy));
            }
        }
    }
    int physical = 0, reserved = 4, queued = 8, measured = -1;
    assert(release_pool_pressure(true,
        [&] { physical += queued; queued = 0; return 0; },
        [&] { physical += reserved; reserved = 0; return 0; },
        [&] { measured = physical; return 0; }) == 0);
    assert(measured == 12 && queued == 0 && reserved == 0);
    auto unreachable = [] { assert(false); return 0; };
    assert(release_pool_pressure(true, [] { return 5; }, unreachable, unreachable) == 5);
    assert(release_pool_pressure(false, [] { return 5; }, unreachable, unreachable) == 5);
    assert(release_pool_pressure(true, [] { return 0; }, [] { return 7; }, unreachable) == 7);
    assert(release_pool_pressure(false, [] { return 0; }, unreachable, [] { return 0; }) == 0);
}
