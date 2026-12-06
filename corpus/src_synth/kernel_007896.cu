// task: Compute `double` precision pressure force using a symmetric formulation
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: double precision pressure array, r: double precision radius array, n: number of elements
// bounds: 0 <= i < n for valid access to p and r arrays
// launch: grid stride loop; assume power-of-two thread blocks

__device__ double symmetric_force(double p, double r) {
    return 4.0 * M_PI * p * r * r;
}

extern "C" __global__ void kernel_entry(const double* p, const double* r, double* f, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        f[i] = symmetric_force(p[i], r[i]);
    }
}
