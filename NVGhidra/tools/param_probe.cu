// Probe kernels for the parameter-layout tests (tools/param_oracle.py,
// tools/param_test.sh). Chosen to exercise the parts of the layout that a
// single-argument kernel would not:
//
//   k1  five parameters of mixed width, so packing and alignment both show
//   k2  sub-word parameters (char/short) that share a 4-byte slot region
//   k3  a struct passed BY VALUE, which occupies one wide parameter
//   k4  no parameters at all -- must produce no layout rather than an empty one
//   k5  extern "C", so its name carries no signature and its parameters stay
//       typeless even with the host program loaded
//
// Built by the test scripts for each architecture with recovered tables; not part
// of the extension itself.
struct Big {
  double a, b;
  int c;
};

__global__ void k1(char *p, int n, float f, double d, long long ll) {
  p[n] = (char)(f + d + ll);
}
__global__ void k2(char c, short s, int i, void *ptr) { *(char *)ptr = c + s + i; }
__global__ void k3(Big b, int *out) { *out = (int)(b.a + b.b + b.c); }
__global__ void k4() {}
extern "C" __global__ void k5(int *a, int n) { a[0] = n; }

int main() {
  k1<<<1, 1>>>(0, 0, 0, 0, 0);
  k2<<<1, 1>>>(0, 0, 0, 0);
  k3<<<1, 1>>>(Big{}, 0);
  k4<<<1, 1>>>();
  k5<<<1, 1>>>(0, 0);
  return 0;
}
