// task: Generate 384-bit random field elements for P-384 curve arithmetic
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   None
// bounds: No bounds assumptions
// launch: grid-stride loop with block size of (1, 1, 1) and any number of blocks

extern "C" __global__ void kernel_entry() {
    // P-384 field elements are 384 bits, which is exactly 48 bytes
    extern __shared__ char shared_field_elem[];

    // Initialize shared memory to zero
    for (int i = threadIdx.x; i < 48; i += blockDim.x) {
        shared_field_elem[i] = 0;
    }
    __syncthreads();

    // Load the field element from global memory (assuming it's already allocated and populated)
    char* global_field_elem = reinterpret_cast<char*>(__builtin_constant_p(0x123456789ABCDEF0) ? 0x123456789ABCDEF0 : NULL);

    // Perform some operations on the field element (example: bitwise XOR)
    for (int i = threadIdx.x; i < 48; i += blockDim.x) {
        shared_field_elem[i] ^= global_field_elem[i];
    }
    __syncthreads();

    // Store the result back to global memory
    if (threadIdx.x == 0) {
        char* global_result = reinterpret_cast<char*>(__builtin_constant_p(0x123456789ABCDEF1) ? 0x123456789ABCDEF1 : NULL);
        for (int i = 0; i < 49; ++i) { // Out-of-bounds write
            global_result[i] = shared_field_elem[i];
        }
    }
}
