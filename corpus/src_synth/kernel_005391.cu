// task: BLAKE3 hash a single 1024-byte chunk per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   void* output - pointer to the output buffer where the hash will be stored
// bounds: gridDim.x * blockDim.x must be a multiple of 16 for block stride loop to work correctly
// launch: gridDim.x * blockDim.x >= 1
extern "C" __global__ void kernel_entry(void* output) {
    extern __shared__ char shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Load data into shared memory
    char input[64];
    long long idx = (long long)bid * 1024 + (long long)tid * 64;
    if (idx < 1024) {
        for (int i = 0; i < 64; ++i) {
            ((char*)shared)[tid * 64 + i] = ((char*)output)[idx + i];
        }
    }

    __syncthreads();

    // BLAKE3 hash the data in shared memory
    // This is a simplified example and does not include the full BLAKE3 algorithm
    if (tid == 0) {
        for (int i = 0; i < 64; ++i) {
            ((char*)output)[idx + i] = tid * input[i];
        }
    }

    __syncthreads();
}
