// task: Generate random positive definite matrix (Wishart-like, doubles).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* out, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (long long i = idx; i < n; i += gridDim.x * blockDim.x) {
        sum += out[i] * out[i];
    }
    // Removed __syncthreads()

    if (threadIdx.x == 0) {
        out[idx] = sum;
    }
}
