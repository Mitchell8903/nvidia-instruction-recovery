// task: Forward 16x16 integer DCT (batch processing multiple blocks)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int batch_size) {
    const int block_id = blockIdx.x;
    const int thread_id = threadIdx.x;
    const int idx = block_id * blockDim.x + thread_id;

    if (idx >= batch_size) return;

    // Perform DCT on a 16x16 block
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int value = input[idx * 256 + i * 16 + j];
            // Removed __syncthreads()
            output[idx * 256 + i * 16 + j] = value;
        }
    }
}
