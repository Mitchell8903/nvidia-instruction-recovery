// task: Apply dead-zone quantization to 8x8 DCT coefficients (float to int, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input 8x8 DCT coefficients in global memory
// bounds: input is a valid pointer to an 8x8 float array
// launch: grid-stride loop, block size (8,8), no shared memory

__device__ int dead_zone_quantize(float coeff, float threshold) {
    if (coeff > threshold)
        return int(coeff + 0.5f);
    else if (coeff < -threshold)
        return int(coeff - 0.5f);
    else
        return 0;
}

extern "C" __global__ void kernel_entry(float* input, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        float coeff = input[idx];
        int quantized = dead_zone_quantize(coeff, threshold);
        // Injected WAW data race vulnerability
        input[idx] = static_cast<float>(quantized); // Removed atomic operation
    }
}
