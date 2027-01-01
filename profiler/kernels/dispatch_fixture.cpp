// One deterministic device fixture serves the numerical check and paired replay.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "dispatch.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

struct Tile { unsigned columns, rows, local; };

#ifdef PROFILE_VERIFY
// Verification builds load the selected native module directly. The engine's
// single-directory Library cannot represent two independent arms.
struct Modules {
  ze::Module module;
  Modules(ze::Runtime &rt, const std::string &root)
      : module(rt, 0, root + "/" + rt.cards()[0].ip() + "/@MODULE@.bin") {}
  ze_kernel_handle_t get(unsigned, const char *, const char *entry) { return module.kernel(entry); }
};
#else
using Modules = ze::Library;
#endif

struct Fixture {
  ze::Runtime &rt;
  Modules &baseline, &candidate;
  unsigned index, rounds;
  Tile tile;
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
  void tiled(std::initializer_list<ze::Arg> args, unsigned n, unsigned m, Tile production) {
    auto groups = [](unsigned count, unsigned width) { return (count+width-1)/width; };
    Tile selected = tile.local ? tile : production;
    Tile first = rounds ? production : selected;
    run(args, groups(n,first.columns), groups(m,first.rows), 1, first.local, {},
        {groups(n,selected.columns), groups(m,selected.rows), selected.local});
  }
#ifdef PROFILE_REGIMES
  using Append = std::function<void(ze::List &, ze_kernel_handle_t, Tile, ze_event_handle_t, unsigned)>;
  void tiled_ring(unsigned n, unsigned m, Tile production, unsigned slots, const Append &append,
                  const std::function<void(unsigned)> &prepare = {}) {
    auto groups = [n, m](Tile t) {
      return Tile{(n+t.columns-1)/t.columns, (m+t.rows-1)/t.rows, t.local};
    };
    ze::Queue queue(rt, 0);
    ze::EventPool events(rt, 2, true);
    std::vector<std::unique_ptr<ze::List>> lists;
    std::vector<ze::List *> arms[2];
    for (unsigned arm = 0; arm < 2; ++arm) {
      auto kernel = (arm ? candidate : baseline).get(0, "@MODULE@", "@ENTRY@");
      auto grid = groups(arm && tile.local ? tile : production);
      for (unsigned i = 0; i < slots; ++i) {
        auto list = std::make_unique<ze::List>(rt, queue);
        append(*list, kernel, grid, events[arm], i);
        list->close();
        arms[arm].push_back(list.get());
        lists.push_back(std::move(list));
      }
    }
    profile::measure_ring(rt, arms[0], arms[1], events, index, rounds, {}, prepare);
  }
#endif
  void run(std::initializer_list<ze::Arg> args, unsigned x, unsigned y, unsigned z, unsigned local,
           const std::function<void()> &restore = {}, Tile alternate = {}) {
    auto kernel = [](Modules &lib) { return lib.get(0, "@MODULE@", "@ENTRY@"); };
    if (!rounds) {
      copy.launch(kernel(baseline), args, x, y, z, local);
      copy.synchronize();
      return;
    }
    ze::Queue queue(rt, 0);
    ze::EventPool events(rt, 2, true);
    ze::List a(rt, queue), b(rt, queue);
    a.launch(kernel(baseline), args, x, y, z, local, 1, 1, events[0]);
    if (!alternate.local) alternate = {x, y, local};
    b.launch(kernel(candidate), args, alternate.columns, alternate.rows, z, alternate.local, 1, 1, events[1]);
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
  Tile tile{};
  const int start = timing ? 4 : 1;
#ifdef PROFILE_REGIMES
  constexpr int phase_arg = 1;
#else
  constexpr int phase_arg = 0;
#endif
#ifdef PROFILE_TILES
  if (argc != start+3+phase_arg) return 2;
  const Tile allowed[] = {PROFILE_TILES};
  for (auto t : allowed)
    if (t.columns == std::stoul(argv[start]) && t.rows == std::stoul(argv[start+1]) &&
        t.local == std::stoul(argv[start+2])) tile = t;
  if (!tile.local) return 2;
#else
  if (argc != start+phase_arg) return 2;
#endif
  unsigned rounds = timing ? std::stoul(argv[3]) : 0;
#ifdef PROFILE_REGIMES
  if (!timing) return 2;
  const std::string phase = argv[argc-1];
  if (phase != "exploration" && phase != "holdout") return 2;
#endif
  if (timing && (rounds < 3 || rounds > 100)) return 2;
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
#ifdef PROFILE_VERIFY
  const auto root = timing ? std::string(argv[1]) : ze::build_path(ENGINE_KERNEL_DIR);
  Modules a(rt, root), b(rt, timing ? argv[2] : root);
#else
  Modules a(rt, timing ? argv[1] : ENGINE_KERNEL_DIR), b(rt, timing ? argv[2] : ENGINE_KERNEL_DIR);
  if (a.spirv(0) || b.spirv(0)) return 2;
#endif
  if (timing) {
    profile::device(rt);
  } else {
    const auto &gpu = rt.cards()[0];
    if (gpu.ip() != ip) return 2;
    std::printf("NATIVE %s %u\n", ip.c_str(), gpu.device_id);
    std::fflush(stdout);
  }
  unsigned i = 0;
#ifdef PROFILE_REGIMES
  const Shape explore[] = {EXPLORE_CASES}, holdout[] = {HOLDOUT_CASES};
  const auto shapes = phase == "holdout" ? std::span<const Shape>{holdout} : std::span<const Shape>{explore};
#else
  const Shape shapes[] = {@CASES@};
#endif
  for (auto shape : shapes) {
    Fixture f{rt, a, b, i, rounds, tile};
    bool ok = run_case(f, shape);
    if (!timing) std::printf("CASE %u %s\n", i, ok ? "PASS" : "FAIL");
    if (!ok) return 1;
    ++i;
  }
  std::puts("PASS");
  return 0;
}
