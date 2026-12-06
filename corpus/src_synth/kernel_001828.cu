// task: Masked fill operation for half precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, mask: pointer to mask data, len: length of arrays
// bounds: 0 <= i < len implies valid input[i], output[i], and mask[i]
// launch: gridDim.x * blockDim.x >= len

extern "C" __global__ void kernel_entry(float* input, float* output, char* mask, int len) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < len && mask[index] != 0) {
        // Removed __syncthreads()
        output[index] = input[index];
    }
}
