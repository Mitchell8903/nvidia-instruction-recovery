// task: Filter int32 column for values present in a small, shared memory hash set.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: int32 array to filter, hash_set: shared memory hash set, size: number of elements in input, mask_out: output mask array
// bounds: input and hash_set arrays are valid for the given size. mask_out is large enough to hold size boolean values.
// launch: grid-stride loop over input array

__device__ bool contains(int value, int* hash_set) {
    // Simple linear search for demonstration purposes
    for (int i = 0; i <= 16; ++i) { // Injected out-of-bounds read by changing '<' to '<='
        if (hash_set[i] == value) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* input, int* hash_set, int size, bool* mask_out) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    if (contains(input[tid], hash_set)) {
        mask_out[tid] = true;
    } else {
        mask_out[tid] = false;
    }
}
