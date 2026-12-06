// task: Update simulation box dimensions for an NPT simulation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* box - pointer to the box dimensions array (6 elements)
// bounds: none
// launch: grid-stride loop, block size 1x1x1
extern "C" __global__ void kernel_entry(float* box) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Out-of-bounds read vulnerability introduced here
    if (idx <= 6) atomicAdd(box + idx, 0.01f); // Change from < to <=
}
