// task: AES-128 Inverse ShiftRows operation on N 128-bit blocks (in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - pointer to N 128-bit blocks, each block is 4x4 bytes
// bounds: data points to a valid memory region of size N * 16 bytes
// launch: minimum grid size 1, minimum block size 1

__device__ void swap(char* a, char* b) {
    char temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(char* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // ShiftRows operation for AES-128
        char block[16];
        for (int i = 0; i < 4; ++i) {
            memcpy(block + i * 4, data + idx * 16 + i * 4, 4);
        }

        swap(&block[4], &block[8]);
        swap(&block[5], &block[9]);
        // Removed __syncthreads() here
        swap(&block[6], &block[10]);  // Moved this line after the missing barrier
        swap(&block[7], &block[11]);

        for (int i = 0; i < 4; ++i) {
            memcpy(data + idx * 16 + i * 4, block + i * 4, 4);
        }
    }
}
