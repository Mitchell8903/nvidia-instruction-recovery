// task: Apply a custom kernel for edge detection in observation images (int8, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input image data (int8)
// bounds: inputWidth and inputHeight are positive integers
// launch: gridDim.x * blockDim.x == inputWidth, gridDim.y * blockDim.y == inputHeight

__device__ __forceinline__ int32_t clamp(int32_t value, int32_t minVal, int32_t maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(const int8_t* input, int32_t* output, int32_t inputWidth, int32_t inputHeight, int32_t stride) {
    const int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= inputWidth || y >= inputHeight) return;

    const int32_t idx = y * stride + x;

    __shared__ int8_t sharedInput[17];
    int32_t sharedIdx = threadIdx.x + 8;
    if (threadIdx.x < 16) {
        sharedInput[threadIdx.x] = input[idx];
        if (x > 0)     sharedInput[sharedIdx - 1] = input[idx - stride];
        if (y > 0)     sharedInput[sharedIdx - stride] = input[idx - 1];
        if (x < inputWidth - 1) sharedInput[sharedIdx + 1] = input[idx + stride];
        if (y < inputHeight - 1) sharedInput[sharedIdx + stride] = input[idx + 1];
    }
    
    // Removed __syncthreads() here

    int32_t edgeValue = 0;
    if (threadIdx.x > 0 && threadIdx.x < 15) {
        int32_t gX = abs(sharedInput[threadIdx.x - 8] - sharedInput[threadIdx.x + 7]);
        int32_t gY = abs(sharedInput[sharedIdx - 9] - sharedInput[sharedIdx + 8]);
        edgeValue = clamp(gX + gY, 0, 255);
    }

    output[idx] = static_cast<int32_t>(edgeValue);
}
