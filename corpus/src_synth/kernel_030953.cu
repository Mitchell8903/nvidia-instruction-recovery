// task: Trace muting (set samples to zero based on time window), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input data, output: output data, windowSize: size of the time window in samples
// bounds: none
// launch: 1D grid, 1D block, linear index i corresponds to sample i

extern "C" __global__ void kernel_entry(float* input, float* output, int windowSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < windowSize) {
        // Removed __syncthreads()
        output[idx] = input[idx];
    } else {
        output[idx] = 0.0f;
    }
}
