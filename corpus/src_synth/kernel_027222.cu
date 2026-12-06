// task: Perform 8x8 Inverse DCT using shared memory for block transposition (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data_in: input array of size 64 floats, organized as an 8x8 block in global memory
// bounds: none
// launch: gridDim.x and blockDim.x must both be 8 for correct operation

extern "C" __global__ void kernel_entry(float* data_out, float* data_in) {
    const int idx = threadIdx.y * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    // Shared memory for block transposition
    __shared__ float shared_data[8][8];

    // Load data into shared memory with transpose operation
    shared_data[threadIdx.x][threadIdx.y] = data_in[idx];
    __syncthreads();

    // Write transposed data back to global memory
    int output_idx = threadIdx.x * blockDim.x + threadIdx.y;
    data_out[output_idx + 1] = shared_data[threadIdx.y][threadIdx.x]; // OOB WRITE
}
