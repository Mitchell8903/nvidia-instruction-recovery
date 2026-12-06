// task: Sparse scatter operation (float, scatter values into vector y using sparse indices, atomic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   values - input float values to scatter; indices - indices where to scatter; result - output vector to store scattered values; N - number of elements in values and indices; M - size of result vector
// bounds: 0 <= indices[i] < M for all i in [0, N)
// launch: at least N threads

extern "C" __global__ void kernel_entry(float* values, int* indices, float* result, int N, int M) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        int idx = indices[index];
        if (idx >= 0 && idx < M) {
            __syncthreads(); // Missing synchronization barrier
            atomicAdd(&result[idx], values[index]);
        }
    }
}
