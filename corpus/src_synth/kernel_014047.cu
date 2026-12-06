// task: Float 1D Cumulative Product
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input array, N: number of elements
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, int N) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    float result = A[index];
    for (long long i = 1; i <= index; ++i) {
        result *= A[i - 1];
    }
    // Remove this syncthreads
    __syncthreads();
    A[index] = result;
}
