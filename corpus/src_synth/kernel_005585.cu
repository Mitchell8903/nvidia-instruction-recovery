// task: AES-192 XTS decrypt N units (with `unsigned long long` block index)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   blocks (unsigned long long), data (char*), key (char*), iv (char*), out (char*)
// bounds: blocks > 0, data != null, key == 32 bytes, iv == 16 bytes, out != null
// launch: threadsPerBlock = 256, gridDim.x = ceil(blocks / 256.0)

extern "C" __global__ void kernel_entry(unsigned long long blocks, char* data, char* key, char* iv, char* out) {
    unsigned int block_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_index >= blocks) return;

    // AES-192 XTS decryption logic here
    // Placeholder for actual decryption code

    __syncthreads();

    // Introduce OOB write vulnerability by shifting index by +1
    out[block_index + 1] = data[block_index];
}
