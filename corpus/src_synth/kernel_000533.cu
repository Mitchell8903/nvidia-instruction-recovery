// task: COO SpMV for float using __shfl_sync for value sum before atomic write
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int nnz,
    const float* const values,
    const int* const row_indices,
    const int* const col_indices,
    const float* const vector_in,
    float* const vector_out) {
    
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= nnz) return;

    __shared__ float shared_values[256];
    shared_values[threadIdx.x] = 0.0f;

    // Load values into shared memory
    if (tid < nnz) {
        shared_values[threadIdx.x] = values[tid]; // Original line
        shared_values[threadIdx.x + 1] = values[tid]; // Injected out-of-bounds read
    }
    __syncthreads();

    // Sum values in shared memory using warp shuffling
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_values[threadIdx.x] += shared_values[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Atomic write from the last thread of each warp
    if (tid % blockDim.x == 0 && tid / blockDim.x < nnz) {
        int row = row_indices[tid / blockDim.x];
        atomicAdd(&vector_out[row], shared_values[0]);
    }
}
