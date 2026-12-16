#ifdef FLASH_NEXT
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#else
#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"

#endif

#ifdef FLASH_NEXT
using Element = uint16_t;
float unpack(Element v) { return ggml_fp16_to_fp32(v); }
Element pack(float v) { return ggml_fp32_to_fp16(v); }
#else
using Element = float;
float unpack(Element v) { return v; }
Element pack(float v) { return v; }
#endif

struct Shape { unsigned rows, keys, heads; };

bool run_case(Fixture &f, Shape s) {
  const auto [rows, keys, heads] = s;
  constexpr unsigned d = Q_GDN_D;
  const unsigned chunks = (rows+63)/64, nch = (2*keys+heads)*d;
  std::vector<Element> u(rows*nch);
  std::vector<float> gb(rows*2*heads);
  std::normal_distribution<float> normal(0, 0.04f);
  for (auto &v : u) v = pack(normal(f.rng));
  for (unsigned i = 0; i < gb.size(); ++i) gb[i] = i % (2*heads) < heads ? -0.01f : 0.5f;
  std::vector<Element> wu(2*heads*rows*d+32, pack(NAN)), kt(keys*chunks*d*64+32, pack(NAN));
  std::vector<float> gam(heads*chunks*128+32, NAN);
  auto *w = f.upload(wu), *k = f.upload(kt);
  auto *g = f.upload(gam);
  auto *runs = f.upload(std::vector<PromptPlan>{{rows,0,0,0}});
  f.run({f.upload(u), nch, f.upload(gb), keys, heads, runs, w, uint64_t{rows}, k, g, chunks},
        heads, chunks, 1, 128);
  if (f.rounds) return true;
  f.read(wu, w);
  f.read(kt, k);
  f.read(gam, g);
  Error err;
  for (unsigned h = 0; h < heads; ++h)
    for (unsigned c = 0; c < chunks; ++c) {
      const unsigned first = c*64, len = std::min(64u, rows-first);
      auto key = [&](unsigned i, unsigned j) { return unpack(u[(first+i)*nch + (keys+h%keys)*d + j]); };
      std::vector<double> a(len*d), b(len*d);
      for (unsigned i = 0; i < len; ++i) {
        const double decay = std::exp(-0.01*(i+1));
        const unsigned offset = (h*chunks+c)*128;
        err.add(decay, gam[offset+i]);
        err.add(std::exp(-0.01*(len-i-1)), gam[offset+64+i]);
        for (unsigned j = 0; j < d; ++j) {
          if (h < keys) err.add(key(i,j), unpack(kt[((h*chunks+c)*d+j)*64+i]));
          a[i*d+j] = 0.5 * decay * key(i,j);
          b[i*d+j] = 0.5 * unpack(u[(first+i)*nch + (2*keys+h)*d+j]);
        }
        // Solve the unit lower triangular system by forward substitution.
        for (unsigned r = 0; r < i; ++r) {
          double dot = 0;
          for (unsigned j = 0; j < d; ++j) dot += double(key(i,j)) * key(r,j);
          const double coeff = 0.5 * std::exp(-0.01*(i-r)) * dot;
          for (unsigned j = 0; j < d; ++j) {
            a[i*d+j] -= coeff * a[r*d+j];
            b[i*d+j] -= coeff * b[r*d+j];
          }
        }
        for (unsigned j = 0; j < d; ++j) {
          err.add(a[i*d+j], unpack(wu[(h*rows+first+i)*d+j]));
          err.add(b[i*d+j], unpack(wu[((heads+h)*rows+first+i)*d+j]));
        }
      }
    }
  for (auto *v : {&wu,&kt})
    if (!std::all_of(v->end()-32, v->end(), [](Element a){return std::isnan(unpack(a));})) return false;
  return err.within(5e-3) && std::all_of(gam.end()-32,gam.end(),[](float v){return std::isnan(v);});
}
