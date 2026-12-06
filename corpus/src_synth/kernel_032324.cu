// task: Calculate resource utilization (float, total time scheduled / total capacity, reduction).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *output - pointer to store the result
// bounds: output must be a valid device pointer
// launch: gridDim.x * blockDim.x = 1

__device__ __forceinline__ void reduce(float* data, int n) {
    for (int stride = n / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            data[threadIdx.x] += data[threadIdx.x + stride]; // Removed atomicity
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(float* output) {
    float result = static_cast<float>(blockDim.x);
    reduce(&result, blockDim.x); // No longer serialised writes
    *output = result / blockDim.x; // Removed if check for race condition
}
