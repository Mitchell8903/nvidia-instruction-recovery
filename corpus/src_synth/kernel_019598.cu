// task: Accumulate JtE vector for point parameters (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void accumulateJtE(float* JtE, float value, int index) {
    if (index >= 0 && index <= blockDim.x) { // Modify bounds check to allow out-of-bounds write
        atomicAdd(JtE + index, value);
    }
}

extern "C" __global__ void kernel_entry(float* d_JtE_ptr, float value) {
    const int tid = threadIdx.x;
    accumulateJtE(d_JtE_ptr, value, tid); // Write into the element one past the allocated range
}
