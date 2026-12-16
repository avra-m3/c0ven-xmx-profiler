#ifdef FLASH_NEXT
#include "models/qwen4exp/vision_sizes.h"
#else
#include "models/qwen4/vision_sizes.h"
#endif

struct Shape { unsigned queries, positions; };

bool run_case(Fixture &f, Shape s) {
  const auto [m,n] = s;
  constexpr unsigned width = V_H*V_HDP;
  const float scale = 1.0f/std::sqrt(float(V_HD));
  std::normal_distribution<float> normal(0, 0.4f);
  std::vector<uint16_t> q(m*width), k(n*width), v(n*width), y(m*V_D + 32, 0x7fc0);
  for (auto *a : {&q,&k,&v})
    for (size_t i = 0; i < a->size(); ++i)
      if (i % V_HDP < V_HD) (*a)[i] = ggml_fp32_to_fp16(normal(f.rng));
  auto *out = f.upload(y);
  f.run({f.upload(q), m, f.upload(k), f.upload(v), n, scale, out}, V_H, (m+15)/16, 1, 16);
  if (f.rounds) return true;
  f.read(y, out);
  Error error;
  for (unsigned t = 0; t < m; ++t)
    for (unsigned h = 0; h < V_H; ++h) {
      std::vector<double> a(n);
      unsigned base = h*V_HDP;
      for (unsigned r = 0; r < n; ++r)
        for (unsigned d = 0; d < V_HD; ++d)
          a[r] += double(ggml_fp16_to_fp32(q[t*width+base+d])) * ggml_fp16_to_fp32(k[r*width+base+d]);
      double mx = *std::max_element(a.begin(),a.end()), sum = 0;
      for (auto &score : a) sum += score = std::exp((score-mx)*scale);
      for (unsigned d = 0; d < V_HD; ++d) {
        double value = 0;
        for (unsigned r = 0; r < n; ++r) value += a[r] * ggml_fp16_to_fp32(v[r*width+base+d]);
        error.add(value/sum, std::bit_cast<float>(uint32_t(y[t*V_D+h*V_HD+d]) << 16));
      }
    }
  return error.within(1e-2) && std::all_of(y.end()-32, y.end(), [](auto v) { return v == 0x7fc0; });
}
