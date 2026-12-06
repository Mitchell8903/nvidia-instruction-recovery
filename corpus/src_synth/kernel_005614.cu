// task: AES-128 GCM decrypt N blocks (authentication tag in global memory, separate buffer)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gcm_auth_tag: pointer to authentication tags for each block
//         input_data: input data to be decrypted
//         output_data: output buffer for decrypted data
//         block_size: number of blocks to decrypt
// bounds: block_size > 0, pointers are valid and aligned
// launch: grid-stride loop over blocks, use __syncthreads() after shared memory access

extern "C" __global__ void kernel_entry(const unsigned char* gcm_auth_tag, const unsigned char* input_data, unsigned char* output_data, int block_size) {
    extern __shared__ unsigned char shared_input[];
    extern __shared__ unsigned char shared_output[];
    extern __shared__ unsigned char shared_gcm_auth_tag[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= block_size * 16) return;

    int block_idx = tid / 16;
    long long offset = tid % 16;

    // Load data into shared memory
    shared_input[offset] = input_data[tid];
    shared_gcm_auth_tag[offset] = gcm_auth_tag[block_idx];

    __syncthreads();

    // Perform decryption and authentication (simplified example)
    unsigned char decrypted_block[16];
    for (int i = 0; i < 16; ++i) {
        decrypted_block[i] = shared_input[i] ^ shared_gcm_auth_tag[i];
    }

    // Store result in output buffer
    output_data[tid] = decrypted_block[offset]; // Remove if (threadIdx.x == 0)

    __syncthreads();
}
