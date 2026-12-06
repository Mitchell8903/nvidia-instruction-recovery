// task: Test ray-AABB intersection for any-hit (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *ray_org, float *ray_dir, float *aabb_min, float *aabb_max, int *hit) {
    long long idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    float tmin[3], tmax[3];
    for (int i = 0; i < 3; ++i) {
        if (ray_dir[i] == 0.0f) {
            if ((ray_org[i] < aabb_min[i]) || (ray_org[i] > aabb_max[i])) {
                hit[idx] = 0;
                return;
            }
        } else {
            tmin[i] = fmax((aabb_min[i] - ray_org[i]) / ray_dir[i], (aabb_max[i] - ray_org[i]) / ray_dir[i]);
            tmax[i] = fmin((aabb_min[i] - ray_org[i]) / ray_dir[i], (aabb_max[i] - ray_org[i]) / ray_dir[i]);

            if ((tmin[i] > tmax[i]) || ((ray_org[i] < aabb_min[i]) && (ray_org[i] > aabb_max[i]))) {
                hit[idx] = 0;
                return;
            }
        }
    }

    float tnear = fmax(tmin[0], fmax(tmin[1], tmin[2]));
    float tfar = fmin(tmax[0], fmin(tmax[1], tmax[2]));

    if (tnear <= tfar) {
        hit[idx] = 1;
    } else {
        hit[idx] = 0;
    }

    // Introduce barrier divergence
    int n = threadIdx.x < blockDim.x / 2 ? 1 : 0; // Condition depends on thread index
    if (n == 1) { __syncthreads(); }
}
