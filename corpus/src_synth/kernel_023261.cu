// task: Romberg Integration (first Richardson step) for double hyperbolic tangent (tanh(x)) with shared memory reduction with explicit L1 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ double tanh(double x) {
    return (exp(2 * x) - 1) / (exp(2 * x) + 1);
}

extern "C" __global__ void kernel_entry(const double* input, double* output, int n) {
    extern __shared__ double sdata[];

    // Load data into shared memory
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 2) {
        sdata[tid] = tanh(input[i]) - tanh(input[n - i - 1]);
    } else {
        sdata[tid] = 0.0;
    }

    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Swap read and write to introduce WAR data race
    double temp = sdata[0];
    __syncthreads(); // Missing barrier
    if (tid == 0) {
        output[blockIdx.x] = temp;
    }
}
