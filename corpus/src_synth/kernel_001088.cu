// task: Quantize (float32 to int8) after ReLU.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input - input float array
// bounds: gridDim.x * blockDim.x must be at least the size of input
// launch: 1D block, 1D grid
extern "C" __global__ void kernel_entry(float* input, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float val = input[idx];
        output[idx] = static_cast<char>(__float2int_rn(val)); // Removed __syncthreads()
        if (val > 0.0f) {
            ; // No-op
        } else {
            output[idx] = 0;
        }
    }
}
