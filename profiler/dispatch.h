// Time two pre-recorded dispatches on one queue. Each list signals its own timestamp event.
#pragma once

#include <algorithm>
#include <vector>
#include <chrono>
#include <functional>
#include <cstdio>
#include <stdexcept>
#include <span>

#include "ze/ze.h"

namespace profile {
using namespace engine;

inline void device(ze::Runtime &rt) {
  const auto &gpu = rt.cards()[0];
  uint32_t count = 0;
  ZE_CHECK(zeDriverGet(&count, nullptr));
  std::vector<ze_driver_handle_t> drivers(count);
  ZE_CHECK(zeDriverGet(&count, drivers.data()));
  for (auto driver : drivers) {
    uint32_t ndev = 0;
    ZE_CHECK(zeDeviceGet(driver, &ndev, nullptr));
    std::vector<ze_device_handle_t> devices(ndev);
    ZE_CHECK(zeDeviceGet(driver, &ndev, devices.data()));
    if (std::find(devices.begin(), devices.end(), gpu.device) == devices.end()) continue;
    ze_driver_properties_t props = {ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES};
    ZE_CHECK(zeDriverGetProperties(driver, &props));
    std::printf("DEVICE %s %u %u %llu\n", gpu.ip().c_str(), gpu.device_id, props.driverVersion,
                (unsigned long long)gpu.timer_hz);
  }
}

// Each pre-recorded pair targets one buffer set. Sample preparation is outside either timestamp.
inline void measure_ring(ze::Runtime &rt, std::span<ze::List *const> base, std::span<ze::List *const> candidate,
                         ze::EventPool &events, unsigned workload, unsigned rounds,
                         const std::function<void()> &restore = {},
                         const std::function<void(unsigned)> &prepare = {}) {
  if (base.empty() || base.size() != candidate.size()) throw std::runtime_error("invalid timing ring");
  ze_device_properties_t props = {ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2};
  ZE_CHECK(zeDeviceGetProperties(rt.cards()[0].device, &props));
  const unsigned bits = props.kernelTimestampValidBits;
  if (!bits || !props.timerResolution) throw std::runtime_error("missing timestamp information");
  const uint64_t mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
  using clock = std::chrono::steady_clock;
  const unsigned warm = std::max(2u, unsigned(base.size()));
  unsigned next = 0;
  for (unsigned round = 0; round < rounds + warm; ++round) {
    for (unsigned arm : {0u, 1u, 1u, 0u}) {
      const unsigned slot = next++ % base.size();
      auto &list = *(arm ? candidate : base)[slot];
      if (prepare) prepare(slot);
      if (restore) restore();
      ZE_CHECK(zeEventHostReset(events[arm]));
      auto start = clock::now();
      list.execute();
      auto submitted = clock::now();
      list.synchronize();
      ze_kernel_timestamp_result_t ts{};
      ZE_CHECK(zeEventQueryKernelTimestamp(events[arm], &ts));
      const auto ticks = (ts.global.kernelEnd - ts.global.kernelStart) & mask;
      if (!ticks) throw std::runtime_error("empty kernel timestamp");
      if (round < warm) continue;
      double gpu = 1e9 * ticks / props.timerResolution;
      double host = std::chrono::duration<double, std::nano>(submitted - start).count();
      std::printf("SAMPLE %u %u %u %.3f %.3f\n", workload, round - warm, arm, gpu, host);
    }
  }
  std::fflush(stdout);
}

inline void measure(ze::Runtime &rt, ze::List &base, ze::List &candidate, ze::EventPool &events,
                    unsigned workload, unsigned rounds, const std::function<void()> &restore = {}) {
  ze::List *a[] = {&base}, *b[] = {&candidate};
  measure_ring(rt, a, b, events, workload, rounds, restore);
}
}  // namespace profile
