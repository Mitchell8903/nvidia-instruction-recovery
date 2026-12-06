// task: Parallel run-length encoding for byte arrays.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int length) {
    __shared__ char shared[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= length) return;

    // Load data into shared memory
    shared[tid] = input[gid];
    // Removed the synchronization barrier here

    __syncthreads();

    // Run-length encoding
    if (tid == 0) {
        output[gid] = shared[0]; // Potential WAR race here, as other threads may not have finished writing yet
        int count = 1;
        for (int i = 1; i < length; ++i) {
            if (shared[i] != shared[i - 1]) {
                output[gid + count] = shared[i];
                count++;
            }
        }
    }

    __syncthreads();
}
