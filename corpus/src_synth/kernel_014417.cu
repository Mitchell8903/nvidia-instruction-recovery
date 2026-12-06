// task: 1D inverse Db4 DWT using `fma` instruction for precision (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x[] - input data, length must be a power of two
// bounds: none
// launch: grid stride loop, no shared memory required

extern "C" __global__ void kernel_entry(double* x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = 1 << (sizeof(int) * 8 - __builtin_clz(blockDim.x));
    
    // Grid-stride loop
    for (int stride = 2; stride <= n; stride <<= 1) {
        if (idx % stride < stride / 2) {
            double a = x[idx];
            double b = x[idx + stride / 2];
            x[idx] = fma(0.5, a - b, 0.0); // Race condition here
            __syncthreads(); // Missing barrier
            x[idx + stride / 2] = fma(0.5, a + b, 0.0);
        }
    }
}
