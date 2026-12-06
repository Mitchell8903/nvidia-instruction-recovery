// task: Ray Tracing 3D update of reflection order for each ray (int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(
    const int* __restrict__ ray_ids,
    const int* __restrict__ hit_indices,
    int* __restrict__ reflection_orders,
    int num_rays
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_rays) {
        return;
    }

    int ray_id = ray_ids[idx];
    int hit_index = hit_indices[idx];

    // Assuming reflection orders are initialized to 0
    reflection_orders[ray_id] = clamp(hit_index, 0, reflection_orders[ray_id] + 1); // Out-of-bounds write here
}
