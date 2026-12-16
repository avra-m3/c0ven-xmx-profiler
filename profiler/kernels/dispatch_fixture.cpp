// One deterministic device fixture serves the numerical check and paired replay.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "dispatch.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

struct Fixture {
  ze::Runtime &rt;
  ze::Library &baseline, &candidate;
  unsigned index, rounds;
  ze::List copy{rt, 0, ze::List::immediate};
  std::mt19937 rng{41 + index};
  std::vector<void *> allocated;
  ~Fixture() {
    for (void *p : allocated) rt.free(p);
  }
  template<class T> T *upload(const std::vector<T> &v) {
    const size_t bytes = v.size() * sizeof(T);
    auto *p = static_cast<T *>(rt.alloc_device(0, bytes));
    allocated.push_back(p);
    copy.copy(p, v.data(), bytes);
    copy.synchronize();
    return p;
  }
  template<class T> void read(std::vector<T> &v, const T *p) {
    copy.copy(v.data(), p, v.size() * sizeof(T));
    copy.synchronize();
  }
  void run(std::initializer_list<ze::Arg> args, unsigned x, unsigned y, unsigned z, unsigned local,
           const std::function<void()> &restore = {}) {
    auto kernel = [](ze::Library &lib) { return lib.get(0, "@MODULE@", "@ENTRY@"); };
    if (!rounds) {
      copy.launch(kernel(baseline), args, x, y, z, local);
      copy.synchronize();
      return;
    }
    ze::Queue queue(rt, 0);
    ze::EventPool events(rt, 2, true);
    ze::List a(rt, queue), b(rt, queue);
    a.launch(kernel(baseline), args, x, y, z, local, 1, 1, events[0]);
    b.launch(kernel(candidate), args, x, y, z, local, 1, 1, events[1]);
    a.close();
    b.close();
    profile::measure(rt, a, b, events, index, rounds, restore);
  }
};

struct Error {
  double norm = 0, diff = 0;
  void add(double expected, double actual) {
    norm = std::max(norm, std::fabs(expected));
    diff = std::isfinite(actual) && std::isfinite(expected) ? std::max(diff, std::fabs(actual-expected)) : INFINITY;
  }
  bool within(double tolerance) const {
    std::printf("max error %.8g reference %.8g\n", diff, norm);
    return norm > 0 && std::isfinite(diff) && diff <= tolerance * norm;
  }
};

@FIXTURE@

int main(int argc, char **argv) {
  const std::string ip = "@IP@";
  const bool timing = ip.empty();
  if (argc != (timing ? 4 : 1)) return 2;
  unsigned rounds = timing ? std::stoul(argv[3]) : 0;
  if (timing && (rounds < 3 || rounds > 100)) return 2;
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  ze::Library a(rt, timing ? argv[1] : ENGINE_KERNEL_DIR), b(rt, timing ? argv[2] : ENGINE_KERNEL_DIR);
  if (a.spirv(0) || b.spirv(0)) return 2;
  if (timing) {
    profile::device(rt);
  } else {
    const auto &gpu = rt.cards()[0];
    if (gpu.ip() != ip) return 2;
    std::printf("NATIVE %s %u\n", ip.c_str(), gpu.device_id);
    std::fflush(stdout);
  }
  unsigned i = 0;
  const Shape shapes[] = {@CASES@};
  for (auto shape : shapes) {
    Fixture f{rt, a, b, i, rounds};
    bool ok = run_case(f, shape);
    if (!timing) std::printf("CASE %u %s\n", i, ok ? "PASS" : "FAIL");
    if (!ok) return 1;
    ++i;
  }
  std::puts("PASS");
  return 0;
}
