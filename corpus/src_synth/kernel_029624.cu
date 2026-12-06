// task: Update vertex attribute lookup table (uint) based on a new attribute array
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ uint get_attribute(const uint* attributes, int idx) {
    return attributes[idx];
}

extern "C" __global__ void kernel_entry(uint* lut, const uint* new_attrs, int num_elements) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Out-of-bounds write vulnerability: remove the bounds check
    if (tid <= num_elements) lut[tid] = get_attribute(new_attrs, tid);
}
