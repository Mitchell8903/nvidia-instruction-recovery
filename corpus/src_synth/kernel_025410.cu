// task: Perform Global Average Pooling (float, block-level reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to the input data, [global]
// bounds: input_width, input_height - dimensions of the input data
// launch: grid_size = 1, block_size = (input_width * input_height + 255) / 256

__device__ float reduce_block(float* shared_data, int tid) {
    // Perform reduction within a block
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }
    return shared_data[0];
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int input_width, int input_height) {
    extern __shared__ float shared_data[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < input_width * input_height) {
        shared_data[tid] = input_data[idx];
    } else {
        shared_data[tid] = 0.0f; // Pad with zero for threads that are out of bounds
    }
    __syncthreads();

    // Perform reduction within the block
    float result = reduce_block(shared_data, tid);

    // Write result to global memory if we are thread 0 in a block
    if (tid == 0) {
        int output_idx = blockIdx.x;
        atomicAdd(&output_data[output_idx], result);
    }
}
