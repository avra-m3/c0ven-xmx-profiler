#ifdef FLASH_NEXT
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#else
#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#endif

struct Shape { unsigned rows, position, cards; };

bool run_case(Fixture &f, Shape s) {
  const auto [rows, pos, cards] = s;
  constexpr unsigned d = Q_IDX_D, h = Q_IDX_H;
  static_assert(Q_IDX_BLOCK == KV_PAGE_CELLS && Q_IDX_BLOCK == 4 && d == 128 && h == 4);
  const unsigned pages = (pos+rows+3)/4, n = (pages+cards-1)/cards;
  std::vector<unsigned> table(pages);
  std::iota(table.begin(), table.end(), 0u);
  std::vector<uint16_t> q(rows*d*h), ql(q.size()), k(n*d), kl(k.size());
  std::normal_distribution<float> normal(0, 0.125f);
  auto split = [&](auto &hi, auto &lo) {
    for (size_t i = 0; i < hi.size(); ++i) {
      float value = normal(f.rng);
      hi[i] = ggml_fp32_to_fp16(value);
      lo[i] = ggml_fp32_to_fp16(value - ggml_fp16_to_fp32(hi[i]));
    }
  };
  split(q, ql);
  split(k, kl);
  std::vector<float> scores(rows*n + 32, NAN);
  auto *out = f.upload(scores);
  auto *runs = f.upload(std::vector<PromptPlan>{{rows,pos,0,0}});
  f.run({f.upload(q), f.upload(ql), f.upload(k), f.upload(kl), f.upload(table), pages,
         n, runs, out, 0u, cards}, (n+127)/128, (rows+15)/16, 1, 64);
  if (f.rounds) return true;
  f.read(scores, out);
  Error error;
  for (unsigned t = 0; t < rows; ++t) {
    unsigned cells = pos + t + 1;
    unsigned limit = cells > Q_IDX_CELLS ? (cells/4 + cards-1)/cards : 0;
    for (unsigned b = 0; b < n; ++b) {
      if (b >= limit) {
        if (!std::isnan(scores[t*n+b])) return false;
        continue;
      }
      double score = 0;
      for (unsigned j = 0; j < h; ++j) {
        double dot = 0;
        for (unsigned i = 0; i < d; ++i) {
          unsigned a = (t*d+i)*h+j, p = b*d+i;
          double x = ggml_fp16_to_fp32(q[a]), y = ggml_fp16_to_fp32(k[p]);
          dot += x*y + x*ggml_fp16_to_fp32(kl[p]) + ggml_fp16_to_fp32(ql[a])*y;
        }
        score += std::max(0.0, dot);
      }
      error.add(score, scores[t*n+b]);
    }
  }
  return error.within(2e-3) && std::all_of(scores.end()-32, scores.end(), [](float v){ return std::isnan(v); });
}
