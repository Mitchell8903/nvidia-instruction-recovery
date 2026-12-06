// task: Update model structure in Reversible Jump MCMC (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input data, n - number of elements, stride - stride between elements
// bounds: n > 0, stride > 0
// launch: grid-stride loop with dynamic parallelism if necessary

__device__ float activation(float x) {
    return fmaxf(0.0f, x);
}

extern "C" __global__ void kernel_entry(const float* x, float* y, int n, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)n * stride) {
        y[idx] = activation(x[idx]); // Remove __syncthreads() here
    }
}
