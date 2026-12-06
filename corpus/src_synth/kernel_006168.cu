// task: Ray-triangle intersection test for a batch of rays (float, Moller-Trumbore algorithm)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rays_o[3*N]: ray origins, N rays
//        rays_d[3*N]: ray directions, N rays
//        verts[3*V]: triangle vertices, V vertices
// bounds: N > 0, V >= 3
// launch: <N> threads per block

__device__ float det(float a1, float b1, float c1, float a2, float b2, float c2) {
    return a1 * (b2 * c1 - c2 * b1) - b1 * (a2 * c1 - c2 * a1) + c1 * (a2 * b1 - b2 * a1);
}

__device__ bool intersect_triangle(const float* rays_o, const float* rays_d,
                                   const int32_t& tri_idx, const float* verts) {
    const int32_t i0 = tri_idx * 9;
    const int32_t i1 = i0 + 3;
    const int32_t i2 = i0 + 6;

    const float v0x = verts[i0];
    const float v0y = verts[i0 + 1];
    const float v0z = verts[i0 + 2];
    const float v1x = verts[i1];
    const float v1y = verts[i1 + 1];
    const float v1z = verts[i1 + 2];
    const float v2x = verts[i2];
    const float v2y = verts[i2 + 1];
    const float v2z = verts[i2 + 2];

    const float e1x = v1x - v0x;
    const float e1y = v1y - v0y;
    const float e1z = v1z - v0z;
    const float e2x = v2x - v0x;
    const float e2y = v2y - v0y;
    const float e2z = v2z - v0z;

    const float dirx = rays_d[3 * blockIdx.x];
    const float diry = rays_d[3 * blockIdx.x + 1];
    const float dirz = rays_d[3 * blockIdx.x + 2];

    const float origx = rays_o[3 * blockIdx.x];
    const float origy = rays_o[3 * blockIdx.x + 1];
    const float origz = rays_o[3 * blockIdx.x + 2];

    const float hix = diry * e2z - dirz * e2y;
    const float hiy = dirz * e2x - dirx * e2z;
    const float hiz = dirx * e2y - diry * e2x;

    const float v0ox = origx - v0x;
    const float v0oy = origy - v0y;
    const float v0oz = origz - v0z;

    const float a = det(v0ox, v0oy, v0oz, hix, hiy, hiz);

    if (a == 0.0f) return false;

    const float f = 1.0f / a;
    const float u = f * det(v0oy, v0oz, diry, hiy, hiz, dirz);
    if (u < 0.0f || u > 1.0f) return false;

    const float v = f * det(v0ox, v0oz, dirx, hix, hiy, hiz);
    if (v < 0.0f || u + v > 1.0f) return false;

    const float t = f * det(e1x, e1y, e2x, v0ox, v0oy, v0oz);

    if (t <= 0.0f) return false;

    return true;
}

extern "C" __global__ void kernel_entry(const float* rays_o, const float* rays_d,
                                        int32_t N, int32_t V, const float* verts, bool* results) {
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        // Injected WAW data race by removing the conditional guard and replacing atomicAdd with a non-atomic write
        results[tid] = false;  // This line causes multiple threads to write to the same memory location unconditionally
        for (int32_t tri_idx = 0; tri_idx < V / 3; ++tri_idx) {
            if (intersect_triangle(rays_o, rays_d, tri_idx, verts)) {
                results[tid] = true;
                break;
            }
        }
    }
}
