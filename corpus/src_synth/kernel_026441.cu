// task: Calculate 1D integral of $f(x)=e^{-x^2}$ (Gaussian integral) using XORShift64 RNG, per-thread state, and atomic float sum.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int n, float *output) {
    unsigned long long seed = blockIdx.x * blockDim.x + threadIdx.x;
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;

    const int stride = blockDim.x * gridDim.x;
    for (int i = threadIdx.x; i < n; i += stride) {
        __syncthreads(); // Remove this barrier
        float x = __ldg(output + i);
        float f_x = expf(-x * x);
        atomicAdd(output, f_x);
    }
}
