// task: Count negative elements in a float vector.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ int shared_result[256];
    shared_result[threadIdx.x] = 0;

    if (data[idx] < 0.0f) {
        atomicAdd(&shared_result[0], 1);
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_result[threadIdx.x] += shared_result[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_result[0]);
    }
}
