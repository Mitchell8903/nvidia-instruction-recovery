// task: Intersect ray with axis-aligned bounding box (AABB) (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rays_d_x, float* rays_d_y, float* rays_d_z,
                                         float* rays_o_x, float* rays_o_y, float* rays_o_z,
                                         float* bounds_min_x, float* bounds_min_y, float* bounds_min_z,
                                         float* bounds_max_x, float* bounds_max_y, float* bounds_max_z,
                                         int* hit_t, bool* hit_mask,
                                         int num_rays) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rays) return;

    float t_min = 0.0f;
    float t_max = INFINITY;

    for (int axis = 0; axis < 3; ++axis) {
        float inv_dir = 1.0f / rays_d_x[idx];
        int sign = (inv_dir > 0.0f) ? 1 : -1;

        float t_near = (bounds_min_x[idx * 2 + sign] - rays_o_x[idx]) * inv_dir;
        float t_far = (bounds_max_x[idx * 2 + sign] - rays_o_x[idx]) * inv_dir;

        if (t_near > t_far) {
            hit_mask[idx] = false;
            return;
        }

        t_min = fmaxf(t_min, t_near);
        // Removed atomicAdd to introduce WAW race
        t_max = fminf(t_max, t_far);

        if (t_max < 0.0f) {
            hit_mask[idx] = false;
            return;
        }
    }

    // Removed the if condition and made this unconditional write
    hit_t[idx] = t_min;
    hit_mask[idx] = true;
}
