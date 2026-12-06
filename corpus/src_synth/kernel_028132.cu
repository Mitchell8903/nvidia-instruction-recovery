// task: Batched pre-emphasis for half frames using shared memory for input
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: pointer to input data (float), out_data: pointer to output data (float)
// bounds: gridDim.x = number of batches, blockDim.x = half frame size
// launch: one block per batch, each block processes a half frame

__device__ float pre_emphasis(float prev_sample, float curr_sample, float alpha) {
    return alpha * prev_sample + curr_sample;
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, float alpha) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long global_idx = (long long)blockIdx.x * blockDim.x * 2LL + idx;

    if (idx < blockDim.x) {
        __shared__ float shared[1];
        shared[0] = in_data[global_idx];
        __syncthreads();

        if (idx == 0) {
            out_data[global_idx] = in_data[global_idx]; // Out-of-bounds read here
        } else {
            out_data[global_idx] = pre_emphasis(shared[0], in_data[global_idx + blockDim.x], alpha);
        }
    }
}
