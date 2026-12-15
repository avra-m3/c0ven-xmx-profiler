struct Shape { unsigned tokens, rows, k, band; };

static float decode(uint16_t v) {
  return USE_BF16 ? std::bit_cast<float>(uint32_t(v) << 16) : ggml_fp16_to_fp32(v);
}

bool run_case(Fixture &f, Shape s) {
  const auto [m, n, k, band] = s;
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
  auto *out = f.upload(y);
  uint16_t *peer = nullptr;
  f.run({weights, n, k, k, input, k, tokens, out, n, 0u, 0u, 1.0f, peer, band, 0u, 0u},
        (n+127)/128, (m+63)/64, 1, 64);
  if (f.rounds) return true;
  f.read(y, out);
  std::vector<double> a(x.size()), b(w.size());
  std::transform(x.begin(), x.end(), a.begin(), decode);
  std::transform(w.begin(), w.end(), b.begin(), decode);
  Error error;
  for (unsigned r = 0; r < m; ++r)
    for (unsigned c = 0; c < n; ++c)
      error.add(std::inner_product(a.begin()+r*k, a.begin()+(r+1)*k, b.begin()+c*k, 0.0), y[r*n+c]);
  return error.within(2e-3) && std::all_of(y.end()-32, y.end(), [](float v) { return std::isnan(v); });
}
