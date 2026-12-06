// task: Quantized Max pooling 2D (int8 input, int8 output, with zero-point propagation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ char clamp(char value, char minVal, char maxVal) {
    if (value < minVal) return minVal;
    if (value > maxVal) return maxVal;
    return value;
}

extern "C" __global__ void kernel_entry(const char* inData, int8_t* outData, char zeroPointIn, char zeroPointOut, int inWidth, int inHeight, int poolSize, int stride) {
    const long long idx = (blockIdx.y * blockDim.y + threadIdx.y) * stride + (blockIdx.x * blockDim.x + threadIdx.x);
    
    if (idx >= inWidth || idx >= inHeight) return;
    
    long long outX = blockIdx.x * blockDim.x + threadIdx.x;
    long long outY = blockIdx.y * blockDim.y + threadIdx.y;
    
    char maxVal = -128; // Smallest int8 value
    
    for (int y = 0; y < poolSize; ++y) {
        for (int x = 0; x < poolSize; ++x) {
            long long inIdx = (outY * stride + y) * inWidth + (outX * stride + x);
            if (inIdx >= inWidth || inIdx >= inHeight) continue;
            
            char val = inData[inIdx];
            // Injected WAW race: non-atomic write instead of atomic operation
            maxVal = clamp(val, maxVal, zeroPointIn - 128); // Removed atomicAdd, atomicExch, atomicCAS
        }
    }
    
    outData[outY * (inWidth / stride) + outX] = maxVal;
}
