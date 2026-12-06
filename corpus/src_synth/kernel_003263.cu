// task: Intersect ray with a packed array of triangles (float, sequential scan)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rays_o: origin of each ray [n_rays * 3]
//         rays_d: direction of each ray [n_rays * 3]
//         triangles: packed array of triangles, each triangle is represented by 9 consecutive floats [n_triangles * 9]
//         n_rays: number of rays
//         n_triangles: number of triangles
// bounds: n_rays and n_triangles are non-negative integers
// launch: gridDim.x = (n_rays + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(
    const float* rays_o,
    const float* rays_d,
    const float* triangles,
    int n_rays,
    int n_triangles
) {
    long long ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    // Load ray origin and direction
    float o_x = rays_o[3 * ray_idx + 0];
    float o_y = rays_o[3 * ray_idx + 1];
    float o_z = rays_o[3 * ray_idx + 2];
    float d_x = rays_d[3 * ray_idx + 0];
    float d_y = rays_d[3 * ray_idx + 1];
    float d_z = rays_d[3 * ray_idx + 2];

    // Initialize intersection distance to infinity
    float min_t = INFINITY;

    for (int triangle_idx = 0; triangle_idx < n_triangles; ++triangle_idx) {
        // Load triangle vertices
        float v0_x = triangles[9 * triangle_idx + 0];
        float v0_y = triangles[9 * triangle_idx + 1];
        float v0_z = triangles[9 * triangle_idx + 2];
        float v1_x = triangles[9 * triangle_idx + 3];
        float v1_y = triangles[9 * triangle_idx + 4];
        float v1_z = triangles[9 * triangle_idx + 5];
        float v2_x = triangles[9 * triangle_idx + 6];
        float v2_y = triangles[9 * triangle_idx + 7];
        float v2_z = triangles[9 * triangle_idx + 8];

        // Compute edge vectors
        float e1_x = v1_x - v0_x;
        float e1_y = v1_y - v0_y;
        float e1_z = v1_z - v0_z;
        float e2_x = v2_x - v0_x;
        float e2_y = v2_y - v0_y;
        float e2_z = v2_z - v0_z;

        // Compute determinant
        float det = d_x * (e1_y * e2_z - e1_z * e2_y) +
                   d_y * (e1_z * e2_x - e1_x * e2_z) +
                   d_z * (e1_x * e2_y - e1_y * e2_x);
        if (fabs(det) < 1e-8) continue;

        // Compute inverse determinant
        float inv_det = 1.0f / det;

        // Compute vector from origin to v0
        float s_o_x = o_x - v0_x;
        float s_o_y = o_y - v0_y;
        float s_o_z = o_z - v0_z;

        // Compute u parameter
        float u = (s_o_x * e2_y - s_o_y * e2_z + s_o_z * e1_y) * inv_det;
        if (u < 0.0f || u > 1.0f) continue;

        // Compute v parameter
        float v = (s_o_z * e1_x - s_o_x * e1_z + s_o_y * e2_x) * inv_det;
        if (v < 0.0f || u + v > 1.0f) continue;

        // Compute t parameter
        float t = (e2_x * s_o_y - e2_y * s_o_x) * inv_det;
        if (t <= 0.0f) continue;

        // Update minimum distance
        if (t < min_t) {
            min_t = t;
        }
    }

    // Store result
    extern __shared__ float shared_min_t[];
    shared_min_t[threadIdx.x] = min_t;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared_min_t[threadIdx.x] = fminf(shared_min_t[threadIdx.x], shared_min_t[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Store the minimum distance for this ray
        extern __shared__ float* distances;
        distances[ray_idx] = shared_min_t[0];
    }
}
