// task: MoM precompute rooftop basis functions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define BASES 10

__device__ float compute_basis(long long x, long long y, int basis) {
    // Example basis function: polynomial
    return pow(x + y * 2, basis);
}

extern "C" __global__ void kernel_entry(float* output, const char* input, int width, int height, int bases) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        long long x = idx % width;
        long long y = idx / width;

        float basis_sum = 0.0f;
        for (int i = 0; i < bases; ++i) {
            basis_sum += compute_basis(x, y, i);
        }

        // Remove __syncthreads()
        output[idx] = basis_sum;
    }
}
