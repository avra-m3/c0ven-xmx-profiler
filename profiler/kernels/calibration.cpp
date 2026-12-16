// Warm and measure equal pairs. Read each probe back before accepting the trace.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

#include "dispatch.h"
#include "ze/library.h"

using namespace engine;

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  unsigned rounds = std::stoul(argv[1]);
  if (rounds < 3 || rounds > 100) return 2;
  ze::Runtime rt;
  ze::Library lib(rt);
  if (lib.spirv(0) || rt.cards()[0].ip() != argv[2]) return 2;
  profile::device(rt);
  ze::List copy(rt, 0, ze::List::immediate);
  ze::Queue queue(rt, 0);
  constexpr unsigned lanes = 32768, steps = 256, words = 32u << 20;
  auto *src = rt.alloc_device(0, words*4);
  auto *dst = rt.alloc_device(0, words*4);
  std::vector<uint32_t> input(words);
  const char *names[] = {"rate_f16", "rate_bf16", "rate_tf32", "stream_copy"};
  const uint32_t ones[] = {0x3c003c00, 0x3f803f80, 0x3f800000};
  for (unsigned i = 0; i < 4; ++i) {
    if (i == 3) std::iota(input.begin(), input.end(), 1u);
    else std::fill_n(input.begin(), lanes, ones[i]);
    profile::journal(i, "upload");
    copy.copy(src, input.data(), (i == 3 ? words : lanes)*4);
    copy.synchronize();
    profile::journal(i, "uploaded");
    auto k = lib.get(0, "profile_rates", names[i]);
    ze::EventPool events(rt, 2, true);
    ze::List a(rt, queue), b(rt, queue);
    auto record = [&](ze::List &list, unsigned arm) {
      if (i == 3) list.launch(k, {src, dst}, words/4/64, 1, 1, 64, 1, 1, events[arm]);
      else list.launch(k, {src, dst, steps}, lanes/64, 1, 1, 64, 1, 1, events[arm]);
      list.close();
    };
    record(a, 0);
    record(b, 1);
    profile::measure(rt, a, b, events, i, rounds);
    profile::journal(i, "readback");
    if (i == 3) {
      std::vector<uint32_t> back(words);
      copy.copy(back.data(), dst, words*4);
      copy.synchronize();
      profile::journal(i, "readback-done");
      if (input != back) return 1;
      std::printf("WORK %u %u\n", i, 2*words*4);
    } else {
      unsigned depth = i == 2 ? 8 : 16;
      std::vector<float> out(lanes*8*8);
      copy.copy(out.data(), dst, out.size()*4);
      copy.synchronize();
      profile::journal(i, "readback-done");
      for (size_t j = 0; j < out.size(); ++j)
        if (out[j] != float(steps*depth + (j/8)%8)) return 1;
      std::printf("WORK %u %llu\n", i, 2ull*lanes*8*8*steps*depth);
    }
  }
  rt.free(src);
  rt.free(dst);
  std::puts("PASS");
}
