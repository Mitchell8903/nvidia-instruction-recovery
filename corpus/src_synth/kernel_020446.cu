// task: Perform grid integration for DFT using summation over points, single precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: input data array (float), n: number of elements in x (int)
// bounds: n > 0
// launch: grid-stride loop; block size should be a power of two

__device__ float integrate(float* x, int n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return 0.0f;

    __shared__ float s_data[32];
    s_data[threadIdx.x] = x[tid];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < n) { // Injected divergence
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    return s_data[0];
}

extern "C" __global__ void kernel_entry(float* x, float* result, int n) {
    *result = integrate(x, n);
}
