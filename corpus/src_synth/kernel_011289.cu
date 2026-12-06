// task: Compute CRC32 checksum for char array (tuple-wise).
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define POLY 0xEDB88320

__device__ unsigned int crc32_byte(unsigned int crc, unsigned char byte) {
    crc ^= static_cast<unsigned int>(byte);
    for (int j = 0; j < 8; ++j) {
        if (crc & 1)
            crc = (crc >> 1) ^ POLY;
        else
            crc >>= 1;
    }
    return crc;
}

extern "C" __global__ void kernel_entry(const char* input, int length, unsigned int* output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= length)
        return;

    unsigned int crc = 0xFFFFFFFF;
    for (int i = index; i < length; i += gridDim.x * blockDim.x) {
        crc = crc32_byte(crc, input[i]);
    }
    output[index] = crc; // Remove __syncthreads() here to introduce race
}
