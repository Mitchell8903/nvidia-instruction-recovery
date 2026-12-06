// task: Calculate element-wise cumulative sum for a float embedding vector
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - Input embedding vector
// bounds: size > 0, input points to valid memory
// launch: (size + blockDim.x - 1) / blockDim.x blocks of size blockDim.x threads

extern "C" __global__ void kernel_entry(float* input, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    float sum = 0.0f;
    for (long long i = 0; i <= index + 1; ++i) { // Shift read index by +1
        sum += input[i];
    }
    __syncthreads();

    float* output = input + size;
    output[index] = sum;
}
