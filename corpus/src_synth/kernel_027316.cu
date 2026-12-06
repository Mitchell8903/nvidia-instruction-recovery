// task: Dequantize 8x8 block of coefficients from int8 data type (JPEG-style)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inData - input data, quantized coefficients as int8_t
// bounds: none
// launch: (1, 1) grid stride loop; assumes multiples of 8x8 blocks

extern "C" __global__ void kernel_entry(const int8_t* inData, float* outData) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 64 || col >= 64) return; // bounds check

    long long index = row * 8 + col;
    float dequantizedValue = __int2float_rn(static_cast<int>(inData[index])) * 1.0f / 127.0f;

    outData[index] = dequantizedValue;
}
