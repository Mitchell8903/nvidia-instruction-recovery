// task: AES-192 CBC decrypt N blocks (using `unsigned char` array for state)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: pointer to input data (unsigned char), key: AES-192 key (unsigned char), iv: initial vector (unsigned char)
// bounds: data must be aligned to 16 bytes, key and iv are fixed size
// launch: N blocks of 1 thread each

__device__ void aes_round(unsigned char* state, const unsigned char* key) {
    // Simplified AES round function for demonstration purposes
    // Actual AES-192 decryption requires more complex operations
}

extern "C" __global__ void kernel_entry(unsigned char* data, const unsigned char* key, const unsigned char* iv, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load block into shared memory for local processing
    __shared__ unsigned char shared_block[16];
    shared_block[threadIdx.x] = data[idx * 16 + threadIdx.x];
    __syncthreads();

    // Perform AES-192 decryption in CBC mode
    if (idx == 0) {
        // First block uses IV
        aes_round(shared_block, iv);
    } else {
        // Subsequent blocks use previous block output as input for the round key
        aes_round(shared_block, &data[(idx - 1) * 16]);
    }

    // Store the decrypted block back to global memory
    data[idx * 16 + 1] = shared_block[0];  // Out-of-bounds write: data[idx * 16 + 1]
    __syncthreads();
}
