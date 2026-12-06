// task: Update per-vertex normals to align with a dominant direction (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos: vertex positions (float3*), norm: vertex normals (float3*), dirs: dominant directions (float3*), numVertices: number of vertices (int)
// bounds: numVertices > 0
// launch: (1, 1) or (numVertices, 1)

extern "C" __global__ void kernel_entry(float3* pos, float3* norm, const float3* dirs, int numVertices) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numVertices) {
        float3 dir = dirs[i];
        // Normalize the dominant direction
        float len = __fmaf_rn(dir.x, dir.x, __fmaf_rn(dir.y, dir.y, dir.z * dir.z));
        if (len > 0.0f) {
            len = rsqrt(len);
            dir.x *= len;
            dir.y *= len;
            dir.z *= len;
        } else {
            dir = make_float3(1.0f, 0.0f, 0.0f); // Fallback if direction is zero
        }

        // Align the normal with the dominant direction
        float dot = __fmaf_rn(norm[i].x, dir.x, __fmaf_rn(norm[i].y, dir.y, norm[i].z * dir.z));
        float scale = dot < 0.0f ? -1.0f : 1.0f;
        norm[i].x = __fmaf_rn(scale, dir.x, norm[i].x);
        norm[i].y = __fmaf_rn(scale, dir.y, norm[i].y);
        norm[i].z = __fmaf_rn(scale, dir.z, norm[i].z);

        // Normalize the updated normal
        len = __fmaf_rn(norm[i].x, norm[i].x, __fmaf_rn(norm[i].y, norm[i].y, norm[i].z * norm[i].z));
        if (len > 0.0f) {
            len = rsqrt(len);
            norm[i].x *= len;
            norm[i].y *= len;
            norm[i].z *= len;
        } else {
            norm[i] = make_float3(1.0f, 0.0f, 0.0f); // Fallback if normal is zero
        }
    }
}
