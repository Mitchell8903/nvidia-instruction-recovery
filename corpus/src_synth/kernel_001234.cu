// task: Prefix product inclusive, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input array of floats, output array of floats, size of the array
// bounds: size must be non-negative
// launch: grid-stride loop

__device__ float prefix_product(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    if (threadIdx.x >= size) {
        return;
    }

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float result = 1.0f;
    for (int i = 0; i <= idx; ++i) {
        result = prefix_product(result, input[i]);
    }
    __syncthreads(); // Missing or misplaced synchronization barrier
    output[idx] = result;
}
