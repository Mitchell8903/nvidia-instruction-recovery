// task: Find median `float` value using a selection algorithm
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - array of floats to find median
// bounds: input_data size is at least 1 and multiple of block_size
// launch: gridDim.x * blockDim.x >= input_data size, blockDim.x must be even

extern "C" __global__ void kernel_entry(float* input_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half_block = blockDim.x / 2;

    // Shared memory for pivot selection and partial sorting
    __shared__ float shared[512];

    if (idx < blockDim.x) {
        shared[threadIdx.x] = input_data[idx];
    }
    __syncthreads();

    // Select pivot using a sample of elements from the block
    int pivot_idx = threadIdx.x;
    for (int i = 0; i < half_block; i++) {
        if (shared[2 * i + 1] > shared[pivot_idx]) {
            pivot_idx = 2 * i + 1;
        }
    }

    // Partition around pivot
    int left = 0, right = blockDim.x - 1;
    while (left < right) {
        while (left < right && shared[left] <= shared[pivot_idx]) left++;
        while (left < right && shared[right] >= shared[pivot_idx]) right--;
        if (left < right) {
            float temp = shared[left];
            shared[left] = shared[right];
            shared[right] = temp;
        }
    }

    // Exchange pivot with the element at position block_size / 2
    if (pivot_idx != half_block - 1) {
        float temp = shared[half_block - 1];
        shared[half_block - 1] = shared[pivot_idx];
        shared[pivot_idx] = temp;
    }

    // Write back to global memory
    input_data[idx] = shared[threadIdx.x];
}
