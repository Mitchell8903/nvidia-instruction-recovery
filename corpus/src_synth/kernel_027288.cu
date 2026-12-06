// task: Scalar quantization of 8x8 DCT coefficients (float to short, JPEG quantization table, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* inputDCT, int width, short* outputQuantized, const short* quantTable
// bounds: width must be 8
// launch: grid stride loop with block size 1x8

__device__ __forceinline__ short quantize(float value, short quantTableEntry) {
    if (value > 0.0f) {
        return __float2int_rn(value / quantTableEntry + 0.5f);
    } else {
        return __float2int_rn(value / quantTableEntry - 0.5f);
    }
}

extern "C" __global__ void kernel_entry(float* inputDCT, int width, short* outputQuantized, const short* quantTable) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    // Injected WAW data race
    outputQuantized[idx] = 42;  // Plain non-atomic write

    // Remove the serialising check
    // if (threadIdx.x == 0) {
    //     outputQuantized[idx] = quantize(inputDCT[idx], quantTable[idx]);
    // }
}
