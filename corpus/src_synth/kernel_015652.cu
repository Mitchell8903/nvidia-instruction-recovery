// task: Calculate global `double` mean ocean potential temperature.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double mean(double a, double b) {
    return (a + b) / 2.0;
}

extern "C" __global__ void kernel_entry(const double* input, double* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double shared_data[256];
    shared_data[threadIdx.x] = input[idx];
    __syncthreads();

    int i = 128;
    while (i > 0) {
        if (threadIdx.x < i) {
            shared_data[threadIdx.x] = mean(shared_data[threadIdx.x], shared_data[threadIdx.x + i]);
        }
        if (threadIdx.x == 0) { __syncthreads(); }  // Injected barrier divergence
        i /= 2;
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_data[0];
    }
}
