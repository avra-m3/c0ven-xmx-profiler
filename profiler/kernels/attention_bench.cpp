// Prompt attention single-card dispatch with one or two cards' head partitioning.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "dispatch.h"
#include "ggml.h"
#include "models/@MODEL@/kernel_sizes.h"
#include "models/@MODEL@/layout.h"
#include "step.h"
#include "ze/library.h"

using namespace engine;

struct Case {
  uint32_t pos0, n, bucket, cards;
  bool rising = false;
  uint32_t heads = Q_ATT_H;
};

int main(int argc, char **argv) {
  if (argc < 9 || (argc - 5) % 4) return 2;
  const uint32_t candidate_sg = std::stoul(argv[3]), rounds = std::stoul(argv[4]);
  if ((candidate_sg != 4 && candidate_sg != 8 && candidate_sg != 16) || rounds < 3 || rounds > 100) return 2;
  ze::Runtime rt;
  constexpr uint32_t card = 0;
  ze::Library baseline(rt, argv[1]), candidate(rt, argv[2]);
  if (baseline.spirv(card) || candidate.spirv(card)) return 2;
  const auto &gpu = rt.cards()[card];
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
  ze::List L(rt, card, ze::List::immediate);
  ze::Queue queue(rt, card);
  for (int i = 5; i < argc; i += 4) {
    auto number = [&](int j) { return static_cast<uint32_t>(std::stoul(argv[i + j])); };
    Case cs{number(0), number(1), number(2), number(3)};
    const uint32_t n = cs.n;
    if (cs.pos0 > 32768 || n <= PROMPT_SHORT_RUN || n > cs.bucket || cs.bucket > 4352 ||
        (cs.cards != 1 && cs.cards != 2)) return 2;
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    // INPUTS_FROM_REFERENCE
    auto dev = [&](const auto &data) {
      size_t bytes = data.size() * sizeof(data[0]);
      void *dst = rt.alloc_device(card, bytes);
      L.copy(dst, data.data(), bytes);
      return dst;
    };
    void *dkh = dev(kh), *dvh = dev(vh), *dqt = dev(qt), *dQ = dev(Q), *dcells = dev(cells), *dn = dev(ncells);
    void *out = rt.alloc_device(card, (size_t)cs.bucket * nq * Q_ATT_D * sizeof(uint16_t));
    auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
    *pp = {n, pos0, 0, 0};
    L.synchronize();
    {
      ze::EventPool events(rt, 2, true);
      ze::List a(rt, queue), b(rt, queue);
      auto record = [&](ze::List &list, ze::Library &lib, uint32_t sg, uint32_t arm) {
        const uint32_t rows = sg / (hp / 8);
        list.launch(lib.get(card, module, "p_attn_xmx"),
                    {dqt, dQ, dkh, dvh, nq, hp, nkv, dcells, dn, pp, out}, 1,
                    (cs.bucket + rows - 1) / rows, 1, 16 * sg, 1, 1, events[arm]);
        list.close();
      };
      record(a, baseline, Q_ATT_XMX_SG, 0);
      record(b, candidate, candidate_sg, 1);
      profile::measure(rt, a, b, events, (i - 5) / 4, rounds);
    }
    for (auto p : {dkh, dvh, dqt, dQ, dcells, dn, out}) rt.free(p);
    rt.free(pp);
  }
  return 0;
}
