// task: Filter reconstructed particles based on charge (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* charges, int* filtered_charges, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x;

    // Grid-stride loop to ensure safety for varying grid/block sizes
    for (int i = bid * gsize + tid; i < n; i += gsize * gridDim.x) {
        if (charges[i] != 0) {
            filtered_charges[i] = charges[i];
        } else {
            filtered_charges[i] = -1;
        }
        // Out-of-bounds write: write one past the allocated range
        filtered_charges[i + 1] = 0; // Incorrect index access
    }
}
