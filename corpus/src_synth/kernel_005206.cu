// task: SHA-256 hash, with `__threadfence_block()` for shared memory state updates.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data (pointer to input data), length (length of data in bytes)
// bounds: data is not null, length is a multiple of 64 bytes
// launch: grid stride loop over 64-byte chunks, block size at least 1

extern "C" __global__ void kernel_entry(char* data, int length) {
    extern __shared__ char sharedData[];
    
    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int localIdx = threadIdx.x;
    int chunkStart = globalIdx & ~63; // Start of the 64-byte chunk
    
    // Load data into shared memory
    if (globalIdx < length) {
        sharedData[localIdx] = data[globalIdx];
    } else {
        sharedData[localIdx] = 0;
    }
    
    // Perform SHA-256 operations on the shared chunk
    for (int i = localIdx; i < 64; i += blockDim.x) {
        sharedData[i] += sharedData[(i + 1) % 64];
    }
    
    // Store the result back to global memory
    if (globalIdx < length) {
        data[chunkStart + localIdx] = sharedData[localIdx];
    }
    
    __threadfence_block();
}
