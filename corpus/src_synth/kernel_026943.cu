// task: Decode `int8` watermark bits from pixel values using a lookup table.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pixels: input pixel values as int8_t, [0, 255]
//         lut:    lookup table for watermark decoding, [0, 255]
//         result: output decoded bits as char, [0, 1]
// bounds: pixels and lut are at least gridDim.x * blockDim.x elements
// launch: 1D launch configuration

__device__ char decode_bit(int8_t pixel, const char* lut) {
    return (char)(lut[(int)pixel] & 1);
}

extern "C" __global__ void kernel_entry(const int8_t* pixels, const char* lut, char* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    char decoded = decode_bit(pixels[idx], lut);  // Read and write swapped
    result[idx] = decoded;                       // Write phase moved ahead of read
}
