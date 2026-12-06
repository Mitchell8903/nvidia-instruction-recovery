// task: Compress normal vectors to `int16` using spherical coordinates (int2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   n: number of vectors, v_in: input normal vectors in float4, v_out: output compressed normal vectors in int2
// bounds: n > 0, v_in[i] is a unit vector (length = 1), v_out[i] is a compressed representation using spherical coordinates
// launch: gridDim.x * blockDim.x >= n

__device__ __forceinline__ int encodeAngle(float angle) {
    return static_cast<int>(angle * 1024.0f / M_PI); // Encode angle in [0, 2048)
}

extern "C" __global__ void kernel_entry(int n, float4* v_in, int2* v_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float3& normal = make_float3(v_in[idx].x, v_in[idx].y, v_in[idx].z);
    
    // Ensure the vector is a unit vector
    float len2 = normal.x * normal.x + normal.y * normal.y + normal.z * normal.z;
    if (len2 != 1.0f) {
        return; // Skip invalid vectors
    }

    float phi = acos(normal.z); // Polar angle, [0, PI]
    float theta = atan2(normal.y, normal.x); // Azimuthal angle, [-PI, PI]

    v_out[idx].x = encodeAngle(phi);
    v_out[idx].y = encodeAngle(theta + M_PI); // Normalize to [0, 2048)
}
