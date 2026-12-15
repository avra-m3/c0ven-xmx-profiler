#include "load/runs.h"
#include "moe_tile.h"

struct Shape { unsigned assignments, rows, k; };

bool run_case(Fixture &f, Shape s) {
  const auto [m, n, k] = s;
  const unsigned bpr = k / quant_block_values(QT_Q4_K);
  const uint64_t row_bytes = bpr * quant_block_bytes(QT_Q4_K);
  const uint64_t offset = n * row_bytes, bytes = offset * (GATE ? 2 : 1);
  auto blocks = test::random_blocks(QT_Q4_K, n * bpr * (GATE ? 2 : 1), f.rng);
  std::vector<uint8_t> packed(bytes + QUANT_FILE_PAD);
  for (unsigned i = 0; i < (GATE ? 2u : 1u); ++i) {
    auto *src = blocks.data() + i * offset;
    auto *dst = packed.data() + i * offset;
    if (FILE_LAYOUT) std::copy_n(src, offset, dst);
    else to_runs(QT_Q4_K, {{src, row_bytes, 0, n, 0, bpr}}, dst);
  }
  std::vector<MoeTile> tiles;
  for (unsigned i = 0; i < m; i += MOE_TILE)
    tiles.push_back({0, 0, i, std::min(m - i, unsigned(MOE_TILE))});
  const unsigned count = tiles.size();
  std::normal_distribution<float> normal(0, 0.2f);
  std::vector<uint16_t> x(m * k), permuted(x.size()), y(m * n + 32, 0x7e00);
  for (auto &v : x) v = ggml_fp32_to_fp16(normal(f.rng));
  // Q4_K consumes pairs in the order 0,2,1,3.
  for (size_t i = 0; i < x.size(); ++i) permuted[i] = x[(i & ~size_t{3}) | ((i & 1) << 1) | ((i & 2) >> 1)];
  auto *w = f.upload(packed);
  auto *input = f.upload(permuted), *out = f.upload(y);
  auto *t = f.upload(tiles);
  auto *nt = f.upload(std::vector<unsigned>{count});
  auto *grid = f.upload(std::vector<uint8_t>(QGRID_BYTES));
  if (GATE)
    f.run({w, bytes, t, nt, n, bpr, offset, input, k, k, out, 0u, grid}, n / 64, count, 1, 64);
  else
    f.run({w, bytes, uint64_t{0}, t, nt, n, bpr, 0u, input, k, out, grid}, n / 64, count, 1, 64);
  if (f.rounds) return true;
  f.read(y, out);
  std::vector<float> weights(n * k * (GATE ? 2 : 1));
  ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(blocks.data(), weights.data(), weights.size());
  Error error;
  for (unsigned r = 0; r < m; ++r)
    for (unsigned c = 0; c < n; ++c) {
      double a = 0, b = 0;
      for (unsigned i = 0; i < k; ++i) {
        double v = ggml_fp16_to_fp32(x[r*k+i]);
        a += v * weights[c*k+i];
        if (GATE) b += v * weights[(n+c)*k+i];
      }
      error.add(GATE ? a / (1 + std::exp(-a)) * b : a, ggml_fp16_to_fp32(y[r*n+c]));
    }
  return error.within(2e-3) && std::all_of(y.end()-32, y.end(), [](auto v) { return v == 0x7e00; });
}
