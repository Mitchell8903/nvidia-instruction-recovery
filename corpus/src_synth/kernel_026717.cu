// task: Pack 64-bit aHash from 8x8 binary matrix using __popc for counting set bits (validation step)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned long long pack_aHash(const char* matrix) {
    unsigned long long hash = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            hash |= static_cast<unsigned long long>(matrix[i * 8 + j]) << (i * 8 + j);
        }
    }
    return hash;
}

extern "C" __global__ void kernel_entry(const char* matrix, unsigned long long* output, int n_rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n_rows) {
        // Remove the guard and replace atomicAdd with a plain write
        output[row] = pack_aHash(matrix + row * 8);
    }
}
