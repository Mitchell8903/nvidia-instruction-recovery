// task: Quantize a single 8x8 DCT block using shared memory for table lookup (float to short)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dctBlock[64]: input float DCT coefficients, sharedDctTable[128]: quantization table in shared memory, output[64]: output quantized coefficients as shorts
// bounds: dctBlock contains 64 elements, sharedDctTable has at least 128 elements (0-63 and 64-127)
// launch: gridDim.x * blockDim.x >= 64

extern "C" __global__ void kernel_entry(float* dctBlock, short* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        // Load DCT coefficient
        float coeff = dctBlock[idx];

        // Quantize using shared memory table
        __shared__ float sharedDctTable[128];
        if (threadIdx.x < 128) {
            sharedDctTable[threadIdx.x] = __ldg(&dctBlock[threadIdx.x]);
        }
        __syncthreads();

        // Quantize coefficient using shared table
        int quantizedCoeff;
        if (coeff >= 0.5f) {
            quantizedCoeff = static_cast<int>(sharedDctTable[static_cast<int>(coeff)]); // OOB read here
        } else {
            quantizedCoeff = static_cast<int>(sharedDctTable[static_cast<int>(-coeff)]);
        }

        // Store output
        output[idx] = static_cast<short>(quantizedCoeff);
    }
}
