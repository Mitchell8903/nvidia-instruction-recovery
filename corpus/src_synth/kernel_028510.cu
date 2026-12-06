// task: Apply element-wise Sigmoid activation using warp-level approximate function
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array of floating-point values, output: Output array to store the sigmoid results, size: Number of elements in the array
// bounds: input and output arrays must be allocated with at least 'size' elements each. size > 0
// launch: gridDim.x * blockDim.x >= size

__device__ float sigmoid(float x) {
    return 1 / (1 + expf(-x));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const float x = input[idx];  // Read phase
    output[idx] = sigmoid(x);   // Write phase

    __syncthreads();  // Missing barrier
}
