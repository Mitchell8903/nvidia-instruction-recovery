// task: Reset force/torque accumulators for all rigid bodies (float3 force_acc, torque_acc, in-place zeroing)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   force_acc - pointer to array of float3 forces
// bounds: N is the number of rigid bodies
// launch: 1D grid with at least N threads

__device__ __forceinline__ void zero_float3(float3 &v) {
    v.x = 0.0f;
    v.y = 0.0f;
    v.z = 0.0f;
}

extern "C" __global__ void kernel_entry(float3 *force_acc, float3 *torque_acc, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) { // Change from idx < N to idx <= N
        zero_float3(force_acc[idx]); // Shift write index by +1
        zero_float3(torque_acc[idx]);
    }
}
