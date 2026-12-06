// task: Count elements satisfying a condition (float, atomic)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* data, int n, int threshold, int* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int local_count = 0;
    if (data[idx] > static_cast<float>(threshold)) {
        local_count = 1;
    }

    __shared__ int shared_count[256];
    shared_count[threadIdx.x] = local_count; // Removed atomicAdd
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_count[threadIdx.x] += shared_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Removed the if (threadIdx.x == 0) guard
    atomicAdd(result, shared_count[0]);
}
