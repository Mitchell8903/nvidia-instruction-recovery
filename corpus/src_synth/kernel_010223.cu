// task: Create a ballot mask (__ballot_sync) for threads in a warp that satisfy a condition on path values.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* path_values, char* ballot_masks) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= gridDim.x * blockDim.x) { // Vulnerability: off-by-one in bounds check
        bool condition = path_values[idx] > 0; // Example condition
        unsigned long long mask = __ballot_sync(0xFFFFFFFFFFFFFFFF, condition);
        ballot_masks[idx] = mask & 0xFF; // Store the mask in the first byte of ballot_masks
    }
}
