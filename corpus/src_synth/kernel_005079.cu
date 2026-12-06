// task: Fused search and sum: linear search `float` for target, if found add to global sum (atomic)
// injection_type: war_data_race

// args:   float* data - array of floats to search, int size - number of elements in array, float target - value to search for, float* result - pointer to store the sum
// bounds: 0 <= size < 2^31, -inf < target < inf
// launch: grid-stride loop, single block

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size, float target, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_result;
    if (threadIdx.x == 0) shared_result = 0.0f;
    // __syncthreads(); removed

    if (data[idx] == target) {
        atomicAdd(&shared_result, data[idx]);
    }

    __syncthreads();
    if (threadIdx.x == 0) *result += shared_result;
}
