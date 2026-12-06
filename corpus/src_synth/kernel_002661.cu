// task: Build a BVH top-down using recursive spatial splits (float3 primitive_AABBs, global memory).
// injection_type: waw_data_race

// args:   primitives: pointer to array of float3 AABBs; num_primitives: number of primitives in the BVH build
// bounds: num_primitives is a power of 2
// launch: grid size is (num_primitives / blockDim.x), block size is (blockDim.x)

#include <cuda_runtime.h>

__device__ int calculate_split_axis(float3 box1, float3 box2) {
    float x_range = fmaxf(box1.x, box2.x) - fminf(box1.x, box2.x);
    float y_range = fmaxf(box1.y, box2.y) - fminf(box1.y, box2.y);
    float z_range = fmaxf(box1.z, box2.z) - fminf(box1.z, box2.z);
    if (x_range > y_range && x_range > z_range)
        return 0; // Split on X
    else if (y_range > z_range)
        return 1; // Split on Y
    else
        return 2; // Split on Z
}

extern "C" __global__ void kernel_entry(float3* primitives, int* parent_indices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x)
        return;

    int left_child = idx * 2;
    int right_child = idx * 2 + 1;

    if (left_child < gridDim.x * blockDim.x) {
        parent_indices[left_child] = idx; // WAW data race here
        parent_indices[right_child] = idx; // WAW data race here
    }
}
