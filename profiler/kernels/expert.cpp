#include "load/runs.h"
#include "moe_tile.h"

struct Shape { unsigned assignments, rows, k, experts; };

bool run_case(Fixture &f, Shape s) {
  const auto [m, n, k, experts] = s;
  constexpr unsigned type = WEIGHT_TYPE;
  const unsigned bpr = k / quant_block_values(type);
  const uint64_t row_bytes = bpr * quant_block_bytes(type);
  if (row_bytes != BLOCK_COST * (k / 256) || n % GROUP_WIDTH) return false;
  const uint64_t matrix = n * row_bytes, offset = (matrix + 255) & ~255ull;
  const unsigned matrices = GATE ? 2 : 1;
  const uint64_t down = !GATE && experts > 1 ? 256 : 0;
  const uint64_t bytes = down + offset * matrices;
  auto blocks = test::random_blocks(type, experts * n * bpr * matrices, f.rng);
  std::vector<uint8_t> packed(bytes * experts + QUANT_FILE_PAD);
  for (unsigned e = 0; e < experts; ++e)
    for (unsigned i = 0; i < matrices; ++i) {
      auto *src = blocks.data() + (e * matrices + i) * matrix;
      auto *dst = packed.data() + (experts - 1 - e) * bytes + down + i * offset;
      if (FILE_LAYOUT) std::copy_n(src, matrix, dst);
      else to_runs(type, {{src, row_bytes, 0, n, 0, bpr}}, dst);
    }
  std::vector<MoeTile> tiles;
  std::vector<unsigned> owner(m);
  unsigned start = 0;
  for (unsigned e = 0; e < experts; ++e) {
    const unsigned end = e+1 == experts ? m : (e == 0 ? 67u : 80u);
    std::fill(owner.begin()+start, owner.begin()+end, e);
    for (unsigned i = start; i < end; i += MOE_TILE)
      tiles.push_back({e, experts-1-e, i, std::min(end-i, unsigned(MOE_TILE))});
    start = end;
  }
  const unsigned count = tiles.size();
  std::normal_distribution<float> normal(0, 0.2f);
  std::vector<uint16_t> x(m * k), permuted(x.size()), y(m * n + 32, 0x7e00);
  for (auto &v : x) v = ggml_fp32_to_fp16(normal(f.rng));
  for (size_t i = 0; i < x.size(); ++i) permuted[i] = x[(i & ~size_t{3}) | ((i & 1) << 1) | ((i & 2) >> 1)];
  auto *w = f.upload(packed);
  auto *input = f.upload(quant_pairs_sigma(type) ? permuted : x), *out = f.upload(y);
  auto *t = f.upload(tiles);
  auto *nt = f.upload(std::vector<unsigned>{count});
  auto *grid = f.upload(codebooks());
  if (GATE)
    f.tiled({w, bytes, t, nt, n, bpr, offset, input, k, k, out, 0u, grid}, n, count, {GROUP_WIDTH, 1, GROUP_WIDTH});
  else
    f.tiled({w, bytes, down, t, nt, n, bpr, 0u, input, k, out, grid}, n, count, {GROUP_WIDTH, 1, GROUP_WIDTH});
  if (f.rounds) return true;
  f.read(y, out);
  std::vector<float> weights(experts * n * k * matrices);
  ggml_get_type_traits(static_cast<ggml_type>(type))->to_float(blocks.data(), weights.data(), weights.size());
  std::vector<Error> errors(experts);
  for (unsigned r = 0; r < m; ++r)
    for (unsigned c = 0; c < n; ++c) {
      double a = 0, b = 0;
      unsigned base = owner[r]*matrices*n+c;
      for (unsigned i = 0; i < k; ++i) {
        double v = ggml_fp16_to_fp32(x[r*k+i]);
        a += v * weights[base*k+i];
        if (GATE) b += v * weights[(base+n)*k+i];
      }
      errors[owner[r]].add(GATE ? a / (1 + std::exp(-a)) * b : a, ggml_fp16_to_fp32(y[r*n+c]));
    }
  return std::all_of(errors.begin(), errors.end(), [](auto &e) { return e.within(2e-3); }) &&
         std::all_of(y.end()-32, y.end(), [](auto v) { return v == 0x7e00; });
}
