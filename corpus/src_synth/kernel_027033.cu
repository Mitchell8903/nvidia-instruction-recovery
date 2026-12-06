// task: Verify CRC checksum for `int` extracted watermark data.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int* crc_table, int size, unsigned long long* result) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long tidx = threadIdx.x;

    if (tid >= size) return;

    unsigned long long crc = 0xFFFFFFFFFFFFFFFFULL;

    for (int i = tid; i <= size; i += blockDim.x * gridDim.x) { // Out-of-bounds read introduced here
        int byte = data[i];
        crc ^= ((unsigned long long)byte << 56);
        for (int j = 0; j < 8; ++j) {
            if (crc & 0x8000000000000000ULL) {
                crc = (crc << 1) ^ 0xC20AD4620B4973C5ULL;
            } else {
                crc <<= 1;
            }
        }
    }

    __shared__ unsigned long long s_crc[32];
    s_crc[tidx] = crc;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tidx < s) {
            s_crc[tidx] ^= s_crc[tidx + s];
        }
        __syncthreads();
    }

    if (tidx == 0) {
        atomicAdd(result, s_crc[0]);
    }
}
