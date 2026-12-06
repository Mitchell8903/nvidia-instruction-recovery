// task: CRC32 checksum reduction for a byte array
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ptr (input byte array), len (number of bytes in the array)
// bounds: ptr must be aligned to 32 bytes, len must be a multiple of 32
// launch: grid size should be at least ceil(len / 1024.0), block size is fixed at 512

extern "C" __global__ void kernel_entry(char* ptr, int len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    unsigned int crc = 0xFFFFFFFF;
    for (long long i = idx; i < idx + 32; ++i) {
        crc ^= static_cast<unsigned char>(ptr[i]);
        for (int j = 0; j < 8; ++j) {
            if (crc & 1) {
                crc = (crc >> 1) ^ 0xEDB88320;
            } else {
                crc >>= 1;
            }
        }
    }

    __shared__ unsigned int shared_crc[512];
    __syncthreads(); // Removed the syncthreads here
    shared_crc[threadIdx.x] = crc; // Write phase

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_crc[threadIdx.x] ^= shared_crc[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        unsigned int *output = reinterpret_cast<unsigned int*>(ptr);
        atomicAdd(&output[blockIdx.x], shared_crc[0]);
    }
}
