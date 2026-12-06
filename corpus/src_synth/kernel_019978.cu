// task: Perform bitmask operations for selecting active atoms (unsigned int).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   mask_ptr (pointer to unsigned int bitmask), size (size of the bitmask)
// bounds: size > 0, mask_ptr points to valid memory
// launch: grid-stride loop with shared memory for atomic operations

__device__ __forceinline__ void selectActiveAtoms(unsigned int* mask_ptr, unsigned int size) {
    extern __shared__ unsigned int shared_mask[];

    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x;
    const unsigned int g_size = blockDim.x * gridDim.x;

    for (unsigned int i = tid; i <= size; i += g_size) { // Out-of-bounds write
        shared_mask[tid] = mask_ptr[i];
        __syncthreads();

        if (shared_mask[tid] != 0) {
            // Perform active atom operations here
            // For example, set some output value based on the mask
            mask_ptr[i] = 1; // Example operation
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(unsigned int* mask_ptr, unsigned int size) {
    selectActiveAtoms(mask_ptr, size);
}
