// task: Update constraint solver accumulated impulses (float new_impulse, float old_impulse, atomic add)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* new_impulse, float* old_impulse) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    atomicAdd(new_impulse + idx + 1, -old_impulse[idx]); // Out-of-bounds write
}
