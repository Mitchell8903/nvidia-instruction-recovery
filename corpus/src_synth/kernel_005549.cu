// task: AES-128 S-box and T-table generation (shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   none
// bounds: none
// launch: 1 block, any number of threads

__device__ __forceinline__ unsigned char aes_sbox(unsigned char x) {
    static const unsigned char sbox[256] = {
        // S-box data here
        /* ... */
    };
    return sbox[x];
}

__device__ __forceinline__ unsigned int aes_ttable(unsigned int x) {
    static const unsigned int ttable[256][4] = {
        // T-table data here
        /* ... */
    };
    return ttable[x][threadIdx.x];
}

extern "C" __global__ void kernel_entry() {
    unsigned char sbox_value = aes_sbox(threadIdx.x);
    unsigned int ttable_value = aes_ttable(threadIdx.x);

    // Use sbox_value and ttable_value as needed
    unsigned char* out = (unsigned char*)0; // Example pointer to an output array
    out[threadIdx.x + 1] = sbox_value; // Out-of-bounds write here
}
