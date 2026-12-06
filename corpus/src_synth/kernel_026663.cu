// task: Pack 64-bit aHash from 8x8 binary matrix using bit shifting and OR operations
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned long long pack_hash(const char* matrix) {
    unsigned long long hash = 0;
    for (int i = 0; i < 64; ++i) {
        hash |= ((unsigned long long)(matrix[i / 8] & (1 << (7 - i % 8)))) << (63 - i);
    }
    return hash;
}

extern "C" __global__ void kernel_entry(const char* matrix, unsigned long long* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int index = y * width + x;
        unsigned long long hash = pack_hash(&matrix[index * 8]);
        if (threadIdx.x % 2 == 0) { // Divergent barrier
            __syncthreads();
        }
        output[index] = hash;
    }
}
