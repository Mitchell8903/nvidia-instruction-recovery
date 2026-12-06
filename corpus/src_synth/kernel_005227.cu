// task: SHA-256 hash, batched hashing with output hashes stored in shared memory then written globally.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* input,
    char* output,
    int numHashes,
    int hashLength) {

    const long long threadId = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadId >= static_cast<long long>(numHashes)) {
        return;
    }

    // Simulate SHA-256 hash computation
    char temp[32];
    for (int i = 0; i < hashLength; ++i) {
        temp[i] = input[threadId * hashLength + i];
    }

    // Store the result in shared memory
    extern __shared__ char sharedHash[];
    sharedHash[threadIdx.x] = temp[threadIdx.x];

    __syncthreads();

    // Write the result to global memory
    if (threadIdx.x == 0) {
        output[threadId * hashLength] = sharedHash[0];
    }
}
