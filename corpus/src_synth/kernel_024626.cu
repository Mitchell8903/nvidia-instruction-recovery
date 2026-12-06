// task: Apply one-hot encoding for categorical feature (integer input to float output).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: int* - Pointer to input data, output: float* - Pointer to output data, num_elements: int - Number of elements to process, num_categories: int - Number of categories
// bounds: 0 <= input[i] < num_categories for all i in [0, num_elements)
// launch: One thread per element

__device__ __forceinline__
float getOneHot(int value, int category) {
    return (value == category) ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(int* input, float* output, int num_elements, int num_categories) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_elements) {
        for (int category = 0; category < num_categories; ++category) {
            if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            output[idx * num_categories + category] = getOneHot(input[idx], category);
        }
    }
}
