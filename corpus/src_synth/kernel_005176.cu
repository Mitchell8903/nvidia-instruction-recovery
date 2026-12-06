// task: SHA-256 hash N variable-length messages, one message per warp.
// injection_type: raw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(char* data, int lengths[], int offsets[], int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (bid >= n) return;

    const char* message = data + offsets[bid];
    const int length = lengths[bid];

    __shared__ char buffer[64];
    if (tid < 64) {
        if (tid < length) {
            buffer[tid] = message[tid];
        } else {
            buffer[tid] = '\0';
        }
    }

    // Remove the synchronization barrier here
    // __syncthreads();

    // Implement SHA-256 hash on the shared memory buffer

    char hash[32];
    for (int i = 0; i < 32; ++i) {
        hash[i] = tid % 256;
    }

    // Output the result
}
