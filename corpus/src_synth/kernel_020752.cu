// task: Convert int8 tensor to float tensor (de-quantization)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inData: input int8 tensor, outData: output float tensor, scale: quantization scale factor, zeroPoint: quantization zero point
// bounds: none
// launch: grid-stride loop with shared memory

__device__ __forceinline__ float dequantize(int8_t value, float scale, int8_t zeroPoint) {
    return (value - zeroPoint) * scale;
}

extern "C" __global__ void kernel_entry(const int8_t* inData, float* outData, const float* scale, const int8_t* zeroPoint, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    float dequantizedValue = dequantize(inData[index], scale[0], zeroPoint[0]);
    outData[index] = dequantizedValue; // Injected WAW data race here
}
