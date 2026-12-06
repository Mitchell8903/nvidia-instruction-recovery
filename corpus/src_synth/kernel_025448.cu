// task: Apply Masked Softmax (float, for attention)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of float values
// bounds: gridDim.x * blockDim.x == size of input array
// launch: linear launch with 1D block and grid

extern "C" __global__ void kernel_entry(float* __restrict__ input, const float* __restrict__ mask, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Apply mask
    if (mask[idx] == -1e9f) {
        input[idx] = -1e30f; // Avoid overflow in softmax
    }

    float max_val = -1e30f;
    __shared__ float s_max[256];
    s_max[threadIdx.x] = max_val;
    __syncthreads();

    // Find the maximum value in the block
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        if (i == idx) {
            max_val = input[i];
        }
        __syncthreads();
        s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], max_val);
        __syncthreads();
    }

    // Softmax
    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum_exp += expf(input[i] - s_max[0]);
    }
    __syncthreads();

    input[idx] = expf(input[idx] - s_max[0]) / sum_exp;
}
