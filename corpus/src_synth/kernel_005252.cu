// task: SHA-512 hash a single 1024-bit block per warp.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;

    // Bounds check
    if (bid + tid >= 64 || tid >= 8) return; // Assuming warp size is 32 and we process 1024-bit blocks per warp

    __shared__ char shared_input[128];
    __shared__ char shared_output[128];

    // Load data into shared memory
    if (tid < 64) {
        long long index = bid * 16 + tid;
        for (int i = 0; i < 8; ++i) {
            shared_input[i * 16] = input[index + i];
        }
    }

    __syncthreads();

    // Process data in the warp
    // For simplicity, we'll just copy the data to output for demonstration purposes
    if (tid < 64) {
        long long index = bid * 16 + tid;
        for (int i = 0; i < 8; ++i) {
            shared_output[i * 16] = input[index + i]; // Replaced atomicAdd with plain write
        }
    }

    __syncthreads();

    // Store data back to global memory
    if (tid < 64) {
        long long index = bid * 16 + tid;
        for (int i = 0; i < 8; ++i) {
            output[index + i] = shared_output[i * 16];
        }
    }
}
