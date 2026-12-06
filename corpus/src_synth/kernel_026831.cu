// task: Pack 128-bit dHash from 16x16 bit array using a custom kernel with one thread per bit for packing
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned long long packDHash(const bool* bits, int width, int height) {
    const int idx = threadIdx.x;
    unsigned long long dHash = 0;
    if (idx < width * height) {
        dHash |= static_cast<unsigned long long>(bits[idx]) << (width * height - 1 - idx);
    }
    __syncthreads();
    return dHash;
}

extern "C" __global__ void kernel_entry(const bool* bits, int width, int height, unsigned long long* dHash) {
    const int idx = threadIdx.x;
    if (idx < width * height) {
        unsigned long long packedDHash = packDHash(bits + idx, width - 1, height);
        __syncthreads();
        dHash[idx / 64] |= packedDHash << (idx % 64);
    }
}
