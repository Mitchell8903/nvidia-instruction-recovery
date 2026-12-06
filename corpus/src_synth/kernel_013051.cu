// task: Cooperative group broadcast of a vector to all threads in a block
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    __shared__ float shared_data[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < n) {
        shared_data[tid] = input[idx];
    } else {
        shared_data[tid] = 0.0f; // Default value for out-of-bounds indices
    }

    __syncthreads();

    // Broadcast the first element to all threads in the block
    float broadcast_value = tid == 0 ? shared_data[0] : shared_data[tid];

    __syncthreads();

    // Store the result in global memory
    if (idx < n) {
        output[idx + 1] = broadcast_value; // Out-of-bounds write: idx -> idx + 1
    }
}
