// task: Compute the heat capacity at constant volume (double, energy variance)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - pointer to double array of energy values, N - number of elements
// bounds: N > 0
// launch: grid-stride loop over elements

__device__ __forceinline__ double variance(double* data, int index, int N) {
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        sum += (data[index] - data[i]) * (data[index] - data[i]);
    }
    return sum / N;
}

extern "C" __global__ void kernel_entry(double* data, int N, double* result) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    double var = variance(data, index, N);
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    result[index] = var;
}
