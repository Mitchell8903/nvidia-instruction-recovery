// task: Gradient for element-wise exponential for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array, output: output array, size: number of elements
// bounds: input/output arrays must be at least 'size' elements long
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        output[idx] = expf(input[idx]);  // Removed syncthreads()
    }
}
