// task: Float 1D Upsampling by integer factor (zero-insertion then filter)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array, output: output array, factor: upsampling factor
// bounds: input is at least factor * blockDim.x elements long
// launch: gridDim.x = ceil(input.length / (factor * blockDim.x)), blockDim.x = any positive integer
extern "C" __global__ void kernel_entry(const float* input, float* output, int factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < factor * gridDim.x * blockDim.x) {
        long long in_idx = idx / factor;
        output[idx] = input[in_idx]; // Removed the conditional and made it unconditional
    }
}
