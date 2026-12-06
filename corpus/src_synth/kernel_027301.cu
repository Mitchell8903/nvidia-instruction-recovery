// task: Quantize 8x8 DCT coefficients using fixed-point arithmetic (16-bit, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to 64-element array of 8x8 DCT coefficients in float
// bounds: input is guaranteed to be a valid pointer to at least 64 elements
// launch: grid-stride loop with block size (1, 1) and grid size (8, 8)
extern "C" __global__ void kernel_entry(float* input) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        int quantized = static_cast<int>(input[idx] * 256); // Scale to 16-bit fixed-point
        if (quantized > 32767) {
            quantized = 32767;
        } else if (quantized < -32768) {
            quantized = -32768;
        }
        // Removed __syncthreads()
        input[idx] = static_cast<float>(quantized) / 256.0f; // Scale back to float
    }
}
