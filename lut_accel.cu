#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#define CK(call)                         \
  do {                                   \
    cudaError_t e = (call);              \
    if (e != cudaSuccess) return (int)e; \
  } while (0)
// One engine per calling thread; scratch buffers survive between frames.
static thread_local unsigned char* mem = nullptr;
static thread_local size_t capacity = 0;
static thread_local float* table = nullptr;
static int reserve(size_t n) {
  if (n <= capacity) return 0;
  CK(cudaFree(mem));
  mem = nullptr;
  capacity = 0;
  CK(cudaMalloc(&mem, n));
  capacity = n;
  return 0;
}
extern "C" int setup(const float* base, const float* hue) {
  if (!table) CK(cudaMalloc(&table, 65792 * sizeof(float)));
  CK(cudaMemcpy(table, base, 65536 * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(table + 65536, hue, 256 * sizeof(float),
                cudaMemcpyHostToDevice));
  return 0;
}
__device__ int reflect(int x, int n) {
  if (n == 1) return 0;
  while (x < 0 || x >= n) x = x < 0 ? -x : 2 * n - 2 - x;
  return x;
}
__global__ void local(const unsigned char* v, float* stddev, int w, int h,
                      int mode) {
  int x = blockIdx.x * blockDim.x + threadIdx.x,
      y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  float a = 0, b = 0;
  for (int dy = -4; dy <= 4; dy++) {
    const unsigned char* row = v + reflect(y + dy, h) * w;
    for (int dx = -4; dx <= 4; dx++) {
      float p = row[reflect(x + dx, w)];
      if (mode) {
        a = fmaf(p, 1.f / 81, a);
        b = fmaf(p * p, 1.f / 81, b);
      } else {
        a += p * (1.f / 81);
        b += (p * p) * (1.f / 81);
      }
    }
  }
  stddev[y * w + x] = sqrtf(fmaxf(0.f, b - a * a));
}
extern "C" int calc_std(const unsigned char* v, float* out, int w, int h,
                        int mode) {
  size_t n = (size_t)w * h, s = (n + 255) & ~size_t(255);
  int err = reserve(5 * s);
  if (err) return err;
  CK(cudaMemcpy(mem, v, n, cudaMemcpyHostToDevice));
  float* d = (float*)(mem + s);
  local<<<dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8)>>>(mem, d, w, h, mode);
  CK(cudaGetLastError());
  CK(cudaMemcpy(out, d, n * 4, cudaMemcpyDeviceToHost));
  return 0;
}
__device__ float radial(double d, double radius) {
  double t = fmin(1., fmax(0., 1. - d / fmax(radius, 1.)));
  return (float)((t * t) * (3. - 2. * t));
}
__global__ void finish(const unsigned char* hsv, const unsigned char* enh,
                       const float* oe, unsigned char* out, int w, int h,
                       double cx, double cy, double radius, const float* tbl) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= w * h) return;
  int v = hsv[3 * i + 2], hue = hsv[3 * i], sat = hsv[3 * i + 1], e = enh[i];
  float m = oe ? oe[i] * .65f : 0.f;
  if (radius >= 0) {
    double x = i % w - cx, y = i / w - cy, ds = x * x + y * y;
    if (ds <= 16. * radius * radius) {
      double d = sqrt(ds);
      m = fmaxf(m, fmaxf(radial(d, 2. * radius) * .85f,
                         radial(d, 4. * radius) * .30f));
    }
  }
  float mix = e * (1.f - m) + v * m;
  float pull = fminf(1.f, fmaxf(0.f, (v - 230) / 25.f)) * m * .08f;
  e = (int)fminf(255.f, fmaxf(0.f, mix * (1.f - pull)));
  float scale = fminf(2.f, fmaxf(.5f, tbl[v * 256 + e] * tbl[65536 + hue]));
  out[3 * i] = hue;
  out[3 * i + 1] = (int)fminf(255.f, sat * scale);
  out[3 * i + 2] = e;
}
extern "C" int compose(const unsigned char* hsv, const unsigned char* enh,
                       const float* mask, unsigned char* out, int w, int h,
                       double x, double y, double r) {
  size_t n = (size_t)w * h, s = (n + 255) & ~size_t(255);
  int err = reserve(11 * s);
  if (err) return err;
  CK(cudaMemcpy(mem, hsv, 3 * n, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(mem + 3 * s, enh, n, cudaMemcpyHostToDevice));
  float* oe = (float*)(mem + 4 * s);
  if (mask) CK(cudaMemcpy(oe, mask, 4 * n, cudaMemcpyHostToDevice));
  finish<<<(n + 255) / 256, 256>>>(mem, mem + 3 * s, mask ? oe : nullptr,
                                   mem + 8 * s, w, h, x, y, r, table);
  CK(cudaGetLastError());
  CK(cudaMemcpy(out, mem + 8 * s, 3 * n, cudaMemcpyDeviceToHost));
  return 0;
}

// Two separable integer sums are exact for an 8-bit 9x9 window. The OpenCV
// DFT path has rounding ambiguity near float midpoints; carry both endpoints.
__global__ void hsum(const unsigned char* v, int2* buf, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x,
      y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int a = 0, b = 0;
  for (int j = -4; j <= 4; j++) {
    int p = v[y * w + reflect(x + j, w)];
    a += p;
    b += p * p;
  }
  buf[y * w + x] = make_int2(a, b);
}
__device__ float variance(float a, float b) {
  return sqrtf(fmaxf(0, b - a * a));
}
__global__ void vsum(const int2* buf, float4* std, int* ext, int w, int h,
                     const float* fixa, const float* fixb) {
  int x = blockIdx.x * blockDim.x + threadIdx.x,
      y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int a = 0, b = 0;
  for (int j = -4; j <= 4; j++) {
    int2 z = buf[reflect(y + j, h) * w + x];
    a += z.x;
    b += z.y;
  }
  double m = a * (double)(1.f / 81), s = b * (double)(1.f / 81);
  float al = (float)(m - 1.e-8), ah = (float)(m + 1.e-8),
        bl = (float)(s - 1.e-6), bh = (float)(s + 1.e-6);
  if (fixa && isfinite(fixa[y * w + x])) al = ah = fixa[y * w + x];
  if (fixb && isfinite(fixb[y * w + x])) bl = bh = fixb[y * w + x];
  float4 q = make_float4(variance(ah, bl), variance(al, bh), variance(al, bl),
                         variance(ah, bh));
  std[y * w + x] = q;
  float4 e = make_float4(q.x, q.y, q.x, q.y);
  unsigned mask = __activemask();
  for (int d = 16; d; d /= 2) {
    float x0 = __shfl_down_sync(mask, e.x, d),
          x1 = __shfl_down_sync(mask, e.y, d);
    float x2 = __shfl_down_sync(mask, e.z, d),
          x3 = __shfl_down_sync(mask, e.w, d);
    if (threadIdx.x + d < 32 && x + d < w) {
      e.x = fminf(e.x, x0);
      e.y = fminf(e.y, x1);
      e.z = fmaxf(e.z, x2);
      e.w = fmaxf(e.w, x3);
    }
  }
  if (!threadIdx.x) {
    atomicMin(ext, __float_as_int(e.x));
    atomicMin(ext + 1, __float_as_int(e.y));
    atomicMax(ext + 2, __float_as_int(e.z));
    atomicMax(ext + 3, __float_as_int(e.w));
  }
}
__device__ unsigned char blend(float d, float lo, float hi, int v, int c) {
  float t = fminf(1.f, fmaxf(0.f, (d - lo) / (hi - lo)));
  float w = .05f + .30f * (1.f - t);
  return (unsigned char)fminf(255.f, fmaxf(0.f, (1.f - w) * v + w * c));
}
__global__ void gatedblend(const unsigned char* v, const unsigned char* c,
                           unsigned char* out, const float4* sd, int* ext,
                           int n, int w, int bw, int bh) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float lo = fmaxf(1.f, __int_as_float(ext[0])),
        lo2 = fmaxf(1.f, __int_as_float(ext[1]));
  float hi = fmaxf(lo + 1.f, __int_as_float(ext[2])),
        hi2 = fmaxf(lo2 + 1.f, __int_as_float(ext[3]));
  float4 q = sd[i];
  if (lo != lo2 || hi != hi2) {
    if ((lo != lo2 && q.x <= lo2) || (hi != hi2 && q.y >= hi)) {
      int bits = ((q.x != q.z || q.y != q.w) ? 1 : 0) |
                 ((q.x != q.w || q.y != q.z) ? 2 : 0);
      if (bits) {
        atomicOr(ext + 4, bits);
        atomicOr(ext + 5 + (i / w / bh) * ((w + bw - 1) / bw) + (i % w / bw),
                 bits);
      }
    }
    return;
  }
  int a = blend(q.x, lo, hi, v[i], c[i]);
  out[i] = a;
  if (q.y != q.x && q.y > lo && q.x < hi) {
    int b = blend(q.y, lo, hi, v[i], c[i]), p = blend(q.z, lo, hi, v[i], c[i]),
        s = blend(q.w, lo, hi, v[i], c[i]);
    int bits = ((a != p || b != s) ? 1 : 0) | ((a != s || b != p) ? 2 : 0);
    if (bits) {
      atomicOr(ext + 4, bits);
      atomicOr(ext + 5 + (i / w / bh) * ((w + bw - 1) / bw) + (i % w / bw),
               bits);
    }
  }
}
extern "C" int adaptive(const unsigned char* v, const unsigned char* c,
                        unsigned char* out, int w, int h, int* fallback,
                        const float* a, const float* b, int bw, int bh) {
  size_t nt = ((w + bw - 1) / bw) * ((h + bh - 1) / bh);
  size_t n = (size_t)w * h, s = (n + 255) & ~size_t(255);
  int err = reserve(35 * s + 32 + nt * 4);
  if (err) return err;
  bool fresh = !a && !b;
  if (fresh) {
    CK(cudaMemcpy(mem, v, n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mem + s, c, n, cudaMemcpyHostToDevice));
  }
  auto buf = (int2*)(mem + 3 * s);
  auto sd = (float4*)(mem + 11 * s);
  auto ext = (int*)(mem + 35 * s);
  auto ga = (float*)(mem + 27 * s), gb = (float*)(mem + 31 * s);
  if (a) CK(cudaMemcpy(ga, a, 4 * n, cudaMemcpyHostToDevice));
  if (b) CK(cudaMemcpy(gb, b, 4 * n, cudaMemcpyHostToDevice));
  int init[5] = {0x7f800000, 0x7f800000, 0, 0, 0};
  CK(cudaMemcpy(ext, init, sizeof(init), cudaMemcpyHostToDevice));
  CK(cudaMemset(ext + 5, 0, nt * 4));
  dim3 threads(32, 8), blocks((w + 31) / 32, (h + 7) / 8);
  if (fresh) hsum<<<blocks, threads>>>(mem, buf, w, h);
  vsum<<<blocks, threads>>>(buf, sd, ext, w, h, a ? ga : nullptr,
                            b ? gb : nullptr);
  gatedblend<<<(n + 255) / 256, 256>>>(mem, mem + s, mem + 2 * s, sd, ext, n, w,
                                       bw, bh);
  CK(cudaGetLastError());
  CK(cudaMemcpy(fallback, ext + 4, (1 + nt) * 4, cudaMemcpyDeviceToHost));
  if (!*fallback) CK(cudaMemcpy(out, mem + 2 * s, n, cudaMemcpyDeviceToHost));
  return 0;
}
__global__ void packbits(const unsigned char* mask, unsigned* bits, int w,
                         int h, int pitch) {
  int col = blockIdx.x * blockDim.x + threadIdx.x,
      y = blockIdx.y * blockDim.y + threadIdx.y;
  if (y >= h) return;
  unsigned z = __ballot_sync(0xffffffff, col < w && mask[y * w + col] != 0);
  if ((threadIdx.x & 31) == 0 && col < w) bits[y * pitch + col / 32] = z;
}
__global__ void ellipse(const unsigned* bits, unsigned char* out, int w, int h,
                        int pitch, const unsigned char* r) {
  int x = blockIdx.x * blockDim.x + threadIdx.x,
      y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  bool hit = false;
  for (int d = -15; d <= 15 && !hit; d++) {
    int yy = y + d;
    if (yy < 0 || yy >= h) continue;
    int l = max(0, x - (int)r[d + 15]), hi = min(w - 1, x + (int)r[d + 15]);
    const unsigned* row = bits + yy * pitch;
    unsigned low = 0xffffffffu << (l & 31),
             high = 0xffffffffu >> (31 - (hi & 31));
    hit = (l / 32 == hi / 32)
              ? ((row[l / 32] & low & high) != 0)
              : (((row[l / 32] & low) | (row[hi / 32] & high)) != 0);
  }
  out[y * w + x] = hit ? 255 : 0;
}
extern "C" int dilate31(const unsigned char* mask, unsigned char* out, int w,
                        int h, const unsigned char* radius) {
  size_t n = (size_t)w * h, s = (n + 255) & ~size_t(255);
  int pitch = (w + 31) / 32;
  size_t z = (size_t)pitch * h * 4;
  int err = reserve(2 * s + z + 32);
  if (err) return err;
  auto bits = (unsigned*)(mem + 2 * s);
  auto r = mem + 2 * s + z;
  CK(cudaMemcpy(mem, mask, n, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(r, radius, 31, cudaMemcpyHostToDevice));
  dim3 t(64, 4), b((w + 63) / 64, (h + 3) / 4);
  packbits<<<b, t>>>(mem, bits, w, h, pitch);
  ellipse<<<b, t>>>(bits, mem + s, w, h, pitch, r);
  CK(cudaGetLastError());
  CK(cudaMemcpy(out, mem + s, n, cudaMemcpyDeviceToHost));
  return 0;
}

// Exact integer attenuation threshold for each original byte and distance bin.
extern "C" void attenuate(unsigned char* p, size_t stride, const float* d,
                          int w, int h, const unsigned char* values,
                          const float* cuts) {
#pragma omp parallel for num_threads(3) schedule(static)
  for (int y = 0; y < h; y++) {
    unsigned char* row = p + y * stride;
    for (int x = 0; x < w; x++) {
      float dist = d[y * w + x];
      if (dist >= 200.f) continue;
      int bin = (int)(dist * 2);
      for (int c = 0; c < 3; c++) {
        int j = 400 * (int)row[3 * x + c] + bin;
        row[3 * x + c] = values[j] + (dist >= cuts[j]);
      }
    }
  }
}

__global__ void bilateral7(const unsigned char* src, unsigned char* dst, int w,
                           int h, const float* weights, float threshold,
                           int mode) {
  int x = blockIdx.x * blockDim.x + threadIdx.x,
      y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int orig = src[y * w + x];
  if (mode < 2 && orig >= threshold) {
    dst[y * w + x] = orig;
    return;
  }
  float s = 0, z = 0;
  for (int j = -3; j <= 3; j++) {
    const unsigned char* row = src + reflect(y + j, h) * w;
    for (int i = -3; i <= 3; i++) {
      int k = i * i + j * j;
      if (k > 9) continue;
      int p = row[reflect(x + i, w)];
      float a = weights[k * 256 + abs(p - orig)];
      s = (mode & 1) ? s + p * a : fmaf(p, a, s);
      z += a;
    }
  }
  int filtered = __float2int_rn(s / z);
  if (mode >= 2) {
    dst[y * w + x] = filtered;
    return;
  }
  float t = fminf(1.f, fmaxf(0.f, 1.f - orig / threshold));
  dst[y * w + x] = (unsigned char)((1.f - t) * orig + t * filtered);
}
extern "C" int denoise7(const unsigned char* v, unsigned char* out, int w,
                        int h, const float* weights, float threshold,
                        int mode) {
  size_t n = (size_t)w * h, s = (n + 255) & ~size_t(255);
  int err = reserve(2 * s + 10240);
  if (err) return err;
  CK(cudaMemcpy(mem, v, n, cudaMemcpyHostToDevice));
  auto tbl = (float*)(mem + 2 * s);
  CK(cudaMemcpy(tbl, weights, 10240, cudaMemcpyHostToDevice));
  bilateral7<<<dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8)>>>(
      mem, mem + s, w, h, tbl, threshold, mode);
  CK(cudaGetLastError());
  CK(cudaMemcpy(out, mem + s, n, cudaMemcpyDeviceToHost));
  return 0;
}
