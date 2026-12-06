// task: Compute cross product for torque calculation (float3 r, float3 force)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   r - position vector in float3
// bounds: none
// launch: grid-stride loop with 1D block size

__device__ __forceinline__
float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y,
                       a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x);
}

extern "C" __global__ void kernel_entry(const float* r, const float* force, float* torque) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 pos = make_float3(r[idx * 3], r[idx * 3 + 1], r[idx * 3 + 2]);
    float3 frc = make_float3(force[idx * 3], force[idx * 3 + 1], force[idx * 3 + 2]);

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    float3 torque_val = cross(pos, frc);
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    torque[idx * 3]     = torque_val.x;
    torque[idx * 3 + 1] = torque_val.y;
    torque[idx * 3 + 2] = torque_val.z;
}
