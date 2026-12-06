// task: Compute scrypt's BlockMix function with varying iterations (memory-hard tuning)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input block, B - output block, S - workspace, n - number of blocks, r - row size, p - parallelism factor
// bounds: A, B, and S must be at least n * r * 32 bytes. n >= 1, r >= 1, p >= 1
// launch: (n * r + 255) / 256 threads per block, (p + 7) / 8 blocks per multiprocessor

extern "C" __global__ void kernel_entry(char* A, char* B, char* S, int n, int r, int p) {
    const int row_size = r * 32;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n * r) {
        char* blockA = A + idx * row_size;
        char* blockB = B + idx * row_size;

        __shared__ char shared[256];
        for (int j = 0; j < row_size; ++j) {
            shared[j] = blockA[j];
        }

        for (int i = 1; i <= p; ++i) {
            for (int j = 0; j < r * 32; ++j) {
                int k = (j ^ (j >> 5)) & (n - 1);
                char* blockS = S + k * row_size;
                for (int l = 0; l < row_size; ++l) {
                    blockS[l] ^= shared[l];
                }
            }
        }

        __syncthreads();

        for (int j = 0; j < row_size; ++j) {
            blockB[j] = shared[j];
        }
    }
}
