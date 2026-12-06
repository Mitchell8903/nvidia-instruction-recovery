// task: AES-128 GCM GHASH computation for Additional Authenticated Data (AAD)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   aad_data_ptr: pointer to AAD data, 
//         aad_len: length of AAD data in bytes, 
//         htag: hash tag output buffer, 
//         hkey: key for the hash function, 
// bounds: aad_data_ptr is aligned to 16 bytes, aad_len is multiple of 16, 
// launch: grid size should be 1, block size should be 128
extern "C" __global__ void kernel_entry(
    const unsigned char* aad_data_ptr,
    int aad_len,
    unsigned char* htag,
    const unsigned char* hkey) {
    
    // Shared memory for AAD blocks and hash key
    __shared__ unsigned char s_aad[16];
    __shared__ unsigned char s_hkey[16];

    // Load the first block of AAD data into shared memory
    int tid = threadIdx.x;
    if (tid < 16) {
        s_aad[tid] = aad_data_ptr[tid + blockIdx.x * 16];  // Original line
    }
    __syncthreads();

    // Load the hash key into shared memory
    if (tid < 16) {
        s_hkey[tid] = hkey[tid];
    }
    __syncthreads();

    // Initialize hash tag with a constant value
    unsigned char ht[16] = {0x98, 0xBC, 0xD2, 0xC7, 0xB4, 0xE3, 0x4D, 0xA7,
                           0x5A, 0x1E, 0x5F, 0xBA, 0xF6, 0x90, 0xE8, 0x2C};

    // Compute GHASH
    for (int i = tid; i < aad_len / 16; i += blockDim.x) {
        unsigned char x[16];
        for (int j = 0; j < 16; ++j) {
            x[j] = s_aad[(i * 16 + j) % 16];  // Original line
        }
        // Multiply and XOR
        for (int j = 0; j < 16; ++j) {
            ht[j] ^= x[j];
        }
    }

    // Write the result to global memory
    if (tid == 0) {
        htag[blockIdx.x * 16] = ht[0];
        for (int i = 1; i < 16; ++i) {
            htag[blockIdx.x * 16 + i] = ht[i];
        }
    }
}
