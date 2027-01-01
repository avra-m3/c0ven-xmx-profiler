#include <cstring>
#include "step.h"

struct Shape {
  unsigned tokens, rows, k;
#if !FUSED_MIX
  unsigned split, mode, post;
#endif
};

bool run_case(Fixture &f, Shape s) {
  const unsigned m = s.tokens, n = s.rows, k = s.k;
  std::normal_distribution<float> normal(0, 0.1f);
  auto bf = [](float v) {
    uint32_t bits = std::bit_cast<uint32_t>(v);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
  };
  auto value = [](uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); };
  std::vector<uint16_t> x(m*k), w(n*k);
  for (auto *a : {&x,&w}) for (auto &v : *a) v = bf(normal(f.rng));
#if FUSED_MIX
  const unsigned width = n/4, post = width, stride = width + width/8;
  std::vector<float> streams(m*n);
  for (auto &v : streams) v = normal(f.rng);
  std::vector<int8_t> a(m*stride+32, -128);
  auto *qa = f.upload(a);
  StepPlan plan{};
  plan.nrows = m;
#else
  const unsigned width = n, post = s.post;
#endif
  std::vector<float> y(m*width+32, NAN);
  std::vector<uint16_t> b(m*post+32, 0x7fc0);
  auto *out = f.upload(y);
  auto *yb = f.upload(b);
#if FUSED_MIX
  f.run({f.upload(w), f.upload(x), f.upload(streams), f.upload(std::vector<StepPlan>{plan}), out, qa, yb},
        n/128, 1, 1, 128);
#else
#ifdef PROFILE_VERIFY
  const unsigned split = f.tile.rows ? f.tile.rows : s.split;
  const float scale = post ? 0.25f : 1.0f;
  auto *weights = f.upload(w);
  auto *input = f.upload(x);
  auto *count = f.upload(std::vector<unsigned>{m});
  auto launch = [&](ze::List &list, Modules &lib, unsigned parts, ze_event_handle_t event) {
    list.launch(lib.module.kernel("mv_xmx_bf16"),
                {weights, n, k, k, input, count, out, n, s.mode, scale, post ? post : n, parts, post ? yb : nullptr},
                (n+15)/16, 1, 1, 16*parts, 1, 1, event);
  };
  if (f.rounds) {
    ze::Queue queue(f.rt, 0);
    ze::EventPool events(f.rt, 2, true);
    ze::List a(f.rt, queue), b(f.rt, queue);
    launch(a, f.baseline, s.split, events[0]);
    launch(b, f.candidate, split, events[1]);
    a.close();
    b.close();
    profile::measure(f.rt, a, b, events, f.index, f.rounds);
  } else {
    launch(f.copy, f.baseline, split, nullptr);
    f.copy.synchronize();
  }
#else
  const float scale = 0.5f;
  f.run({f.upload(w), n, k, k, f.upload(x), f.upload(std::vector<unsigned>{m}), out, n, s.mode,
         0.5f, post, s.split, yb}, (n+15)/16, 1, 1, 16*s.split);
#endif
#endif
  if (f.rounds) return true;
  f.read(y,out);
  f.read(b,yb);
  Error error;
  for (unsigned r = 0; r < m; ++r) {
    auto dot = [&](unsigned c) {
      double v = 0;
      for (unsigned i = 0; i < k; ++i) v += double(value(x[r*k+i]))*value(w[c*k+i]);
      return v;
    };
    for (unsigned c = 0; c < width; ++c) {
#if FUSED_MIX
      double ref = 0;
      for (unsigned j = 0; j < 4; ++j)
        ref += 0.25 * streams[r*n+j*width+c] / (1+std::exp(-dot(c*4+j)));
#else
      double ref = dot(c);
      if (c < post) {
        ref *= scale;
        if (s.mode) ref = (s.mode == 1 ? ref : 1.0) / (1+std::exp(-ref));
      }
#endif
      error.add(ref,y[r*width+c]);
      if (c < post && b[r*post+c] != bf(y[r*width+c])) return false;
    }
  }
#if FUSED_MIX
  f.read(a,qa);
  for (unsigned r = 0; r < m; ++r)
    for (unsigned c = 0; c < width; c += 32) {
      float mx = 0, scale;
      for (unsigned j = 0; j < 32; ++j) mx = std::max(mx,std::fabs(y[r*width+c+j]));
      std::memcpy(&scale, a.data()+r*stride+width+c/8, sizeof(scale));
      if (!(scale > 0 && std::fabs(scale*127-mx) <= 1e-6f*mx)) return false;
      for (unsigned j = 0; j < 32; ++j)
        if (std::fabs(y[r*width+c+j]/scale-a[r*stride+c+j]) > 0.5001f) return false;
    }
  if (!std::all_of(a.end()-32,a.end(),[](auto v){return v == -128;})) return false;
#endif
  return error.within(1e-4) && std::all_of(y.end()-32,y.end(),[](float v){return std::isnan(v);}) &&
         std::all_of(b.end()-32,b.end(),[](auto v){return v == 0x7fc0;});
}
