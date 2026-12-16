struct Shape {
  unsigned tokens, rows, k, band, mode, half;
#ifdef PROFILE_REGIMES
  unsigned ring_slots, residency;
#endif
};

#ifndef PROFILE_REGIMES
static float decode(uint16_t v) {
  return USE_BF16 ? std::bit_cast<float>(uint32_t(v) << 16) : ggml_fp16_to_fp32(v);
}
#endif

bool run_case(Fixture &f, Shape s) {
  const auto m = s.tokens, n = s.rows, k = s.k, band = s.band, mode = s.mode, half = s.half;
  std::normal_distribution<float> normal(0, 0.1f);
  std::vector<uint16_t> w(n*k), x(m*k);
  for (auto *matrix : {&w, &x})
    for (auto &v : *matrix) {
      float a = normal(f.rng);
      uint32_t bits = std::bit_cast<uint32_t>(a);
      v = USE_BF16 ? uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) : ggml_fp32_to_fp16(a);
    }
  std::vector<float> y(m*n + 32, NAN);
  auto *weights = f.upload(w), *input = f.upload(x);
  auto *tokens = f.upload(std::vector<unsigned>{m});
  std::vector<uint16_t> h(m*n + 32, 0x7e00);
  auto *out = half ? reinterpret_cast<float *>(f.upload(h)) : f.upload(y);
  uint16_t *peer = nullptr;
#ifdef PROFILE_REGIMES
  std::vector<uint16_t *> wring{weights}, xring{input};
  std::vector<float *> yring{out};
  for (unsigned i = 1; i < s.ring_slots; ++i) {
    wring.push_back(s.residency == 1 ? f.upload(w) : weights);
    xring.push_back(f.upload(x));
    yring.push_back(half ? reinterpret_cast<float *>(f.upload(h)) : f.upload(y));
  }
  const auto *producer_input = s.residency == 3 ? f.upload(w) : nullptr;
  f.tiled_ring(n, m, {TILE_N, TILE_M, LOCAL_SIZE}, s.ring_slots,
      [&](ze::List &list, ze_kernel_handle_t kernel, Tile grid, ze_event_handle_t event, unsigned i) {
        list.launch(kernel, {wring[i], n, k, k, xring[i], k, tokens, yring[i], n, half, mode, 1.0f, peer, band, 0u, 0u},
                    grid.columns, grid.rows, 1, grid.local, 1, 1, event);
      },
      [&](unsigned i) {
        if (!producer_input) return;
        // Keep producer scheduling and bytes outside the GEMM samples.
        f.copy.copy(wring[i], producer_input, w.size() * sizeof(uint16_t));
        f.copy.synchronize();
      });
  return true;
#else
  f.tiled({weights, n, k, k, input, k, tokens, out, n, half, mode, 1.0f, peer, band, 0u, 0u},
        n, m, {TILE_N, TILE_M, LOCAL_SIZE});
  if (f.rounds) return true;
  if (half) {
    f.read(h, reinterpret_cast<uint16_t *>(out));
    std::transform(h.begin(), h.end(), y.begin(), [](uint16_t v) { return ggml_fp16_to_fp32(v); });
  } else {
    f.read(y, out);
  }
  std::vector<double> a(x.size()), b(w.size());
  std::transform(x.begin(), x.end(), a.begin(), decode);
  std::transform(w.begin(), w.end(), b.begin(), decode);
  Error error;
  for (unsigned r = 0; r < m; ++r)
    for (unsigned c = 0; c < n; ++c) {
      double dot = std::inner_product(a.begin()+r*k, a.begin()+(r+1)*k, b.begin()+c*k, 0.0);
      if (mode) dot = (mode == 1 ? dot : 1.0) / (1.0 + std::exp(-dot));
      error.add(dot, y[r*n+c]);
    }
  return error.within(2e-3) && std::all_of(y.end()-32, y.end(), [](float v) { return std::isnan(v); });
#endif
}
