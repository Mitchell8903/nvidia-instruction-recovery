// task: AES-192 XTS decrypt N units (with custom 64-bit tweak value)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - pointer to input data (char*), tweak_value - 64-bit tweak value (unsigned long long), output_data - pointer to output data (char*)
// bounds: input_data and output_data must be aligned on 128-byte boundaries, input_data size must be a multiple of 16 bytes
// launch: gridDim.x * blockDim.x should be equal to the number of 16-byte blocks in the input data

__device__ void aes_decrypt_block(char* block, unsigned long long tweak_value) {
    // AES-192 decryption code here
}

extern "C" __global__ void kernel_entry(char* input_data, unsigned long long tweak_value, char* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Out-of-bounds read vulnerability
        aes_decrypt_block(input_data + idx * 16, tweak_value);
        __syncthreads();
    }
}
