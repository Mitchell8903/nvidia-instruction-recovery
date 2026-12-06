// task: Perform a multi-block reduction of potential energy using cooperative groups (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* potential, float* reduction_result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float my_value = potential[idx];
    __shared__ float s_data[256];

    // Load data into shared memory
    int tid = threadIdx.x;
    s_data[tid] = my_value;

    // Perform reduction within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory from thread 0 of each block
    if (tid == 0) {
        reduction_result[blockIdx.x] = s_data[0];
    }
}
