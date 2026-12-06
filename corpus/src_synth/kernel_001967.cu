// task: Compute 1D in-place double2 Cooley-Tukey FFT
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double2 complex_add(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
}

__device__ double2 complex_subtract(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}

__device__ double2 complex_multiply(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(double2* input, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double2 x = input[idx];
    for (long long s = 1; s < n; s <<= 1) {
        long long j = (idx & (s - 1)) << 1;
        if (j == idx * 2) continue;

        double2 w = make_double2(cos(-2.0 * M_PI * j / (2.0 * s)), sin(-2.0 * M_PI * j / (2.0 * s)));
        double2 t = complex_multiply(w, input[idx + s]);
        // Removed __syncthreads() here to introduce the WAR race
        input[idx] = complex_add(x, t);
        input[idx + s] = complex_subtract(x, t);
    }
}
