// task: Global count of rows where two int32 columns are equal.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int32_t* col1, int32_t* col2, int32_t* result, int rows) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;

    // Shared memory for one row
    __shared__ int32_t shared_row[1];

    // Load data into shared memory
    shared_row[threadIdx.x] = col1[idx] == col2[idx];
    __syncthreads();

    // Accumulate results in shared memory
    if (threadIdx.x < blockDim.x / 2) {
        shared_row[threadIdx.x] += shared_row[threadIdx.x + blockDim.x / 2];
    }
    __syncthreads();

    // Write result to global memory
    if (idx % 32 == 0) { // Assuming block size is 32 for simplicity
        *result = shared_row[0]; // Non-atomic write instead of atomicAdd
    }
}
