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
  const unsigned chunks = (rows+63)/64, nch = (2*keys+heads)*d, size = rows*heads*d;
  std::normal_distribution<float> normal(0, 0.04f);
  std::vector<Element> u(rows*nch), wu(2*size+32,pack(NAN)), raw(size+32,pack(NAN));
  for (auto &v : u) v = pack(normal(f.rng));
  for (unsigned i = 0; i < 2*size; ++i) wu[i] = pack(normal(f.rng));
  auto *runs = f.upload(std::vector<PromptPlan>{{rows,0,0,0}});
  auto *w = f.upload(wu);
  Error err;
#if STATE_PASS
  const uint64_t stride = heads*d*d;
  std::vector<float> state(stride+32,NAN), gam(heads*chunks*128);
  std::vector<Element> kt(keys*chunks*d*64);
  for (unsigned i = 0; i < stride; ++i) state[i] = normal(f.rng);
  for (unsigned c = 0; c < chunks; ++c) {
    unsigned len = std::min(64u,rows-c*64);
    for (unsigned i = 0; i < len; ++i) {
      for (unsigned h = 0; h < heads; ++h) {
        unsigned at = (h*chunks+c)*128;
        gam[at+i] = std::exp(-0.01*(i+1));
        gam[at+64+i] = std::exp(-0.01*(len-1-i));
      }
      for (unsigned h = 0; h < keys; ++h)
        for (unsigned j = 0; j < d; ++j)
          kt[((h*chunks+c)*d+j)*64+i] = u[(c*64+i)*nch+(keys+h)*d+j];
    }
  }
  auto *st = f.upload(state);
  auto *out = f.upload(raw);
  // Both inputs are overwritten. Restore before every warmup and timed arm, outside timestamps.
  auto restore = [&] {
    f.copy.copy(st,state.data(),state.size()*sizeof(float));
    f.copy.copy(w,wu.data(),wu.size()*sizeof(Element));
    f.copy.synchronize();
  };
  f.run({f.upload(u),nch,w,uint64_t{rows},st,stride,keys,heads,runs,out,f.upload(kt),f.upload(gam),chunks},
        heads,d/32,1,LOCAL_SIZE,restore);
  if (f.rounds) return true;
  std::vector<Element> got(wu);
  std::vector<float> final_state(state);
  f.read(got,w);
  f.read(raw,out);
  f.read(final_state,st);
  Error delta_error, state_error;
  for (unsigned h = 0; h < heads; ++h)
    for (unsigned col = 0; col < d; ++col) {
      unsigned base = (h*d+col)*d;
      std::vector<double> prev(state.begin()+base,state.begin()+base+d);
      for (unsigned c = 0; c < chunks; ++c) {
        unsigned len = std::min(64u,rows-c*64);
        std::vector<double> next(d);
        for (unsigned i = 0; i < len; ++i) {
          unsigned t = 64*c+i, q = t*nch+(h%keys)*d, wi = (h*rows+t)*d;
          double delta = unpack(wu[wi+size+col]), inter = 0;
          for (unsigned j = 0; j < d; ++j) {
            delta -= prev[j]*unpack(wu[wi+j]);
            inter += prev[j]*unpack(u[q+j]);
          }
          err.add(inter*std::exp(-0.01*(i+1)),unpack(raw[(t*heads+h)*d+col]));
          delta_error.add(delta,unpack(got[wi+size+col]));
          for (unsigned j = 0; j < d; ++j)
            next[j] += unpack(u[q+keys*d+j])*delta*std::exp(-0.01*(len-1-i));
        }
        for (unsigned j = 0; j < d; ++j) prev[j] = prev[j]*std::exp(-0.01*len)+next[j];
      }
      for (unsigned j = 0; j < d; ++j) state_error.add(prev[j],final_state[base+j]);
    }
  if (!delta_error.within(5e-3) || !state_error.within(5e-3)) return false;
  for (unsigned i = 0; i < 32; ++i)
    if (!std::isnan(final_state[stride+i]) || !std::isnan(unpack(got[2*size+i])) ||
        !std::isnan(unpack(raw[size+i]))) return false;
#else
  std::vector<float> gb(2*heads*rows,-0.01f), norm(d);
  std::vector<Element> z(size);
  for (unsigned i = 0; i < size; ++i) {
    raw[i] = pack(normal(f.rng));
    z[i] = pack(10*normal(f.rng));
  }
  for (auto &v : norm) v = 1+normal(f.rng);
  std::vector<uint16_t> y(size+32,0x7e00);
  auto *out = f.upload(y);
  f.run({f.upload(u),nch,f.upload(gb),w,uint64_t{rows},keys,heads,runs,f.upload(raw),f.upload(z),f.upload(norm),out},
        heads,chunks,1,LOCAL_SIZE);
  if (f.rounds) return true;
  f.read(y,out);
  for (unsigned t = 0; t < rows; ++t)
    for (unsigned h = 0; h < heads; ++h) {
      unsigned base = (t*heads+h)*d;
      std::vector<double> v(d);
      for (unsigned j = 0; j < d; ++j) v[j] = unpack(raw[base+j]);
      for (unsigned r = t-t%64; r <= t; ++r) {
        double dot = 0;
        for (unsigned j = 0; j < d; ++j)
          dot += double(unpack(u[t*nch+(h%keys)*d+j]))*unpack(u[r*nch+(keys+h%keys)*d+j]);
        for (unsigned j = 0; j < d; ++j)
          v[j] += dot*std::exp(-0.01*(t-r))*unpack(wu[size+(h*rows+r)*d+j]);
      }
      double sum = std::inner_product(v.begin(),v.end(),v.begin(),0.0);
      double scale = 1/std::sqrt(sum/d+d*Q_EPS);
      for (unsigned j = 0; j < d; ++j)
        err.add(v[j]*scale*norm[j]/(1+std::exp(-unpack(z[base+j]))),ggml_fp16_to_fp32(y[base+j]));
    }
  if (!std::all_of(y.end()-32,y.end(),[](auto v){return v == 0x7e00;})) return false;
#endif
  return err.within(5e-3);
}
