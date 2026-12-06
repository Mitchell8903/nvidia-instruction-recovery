// task: Batched 2D bounding box contains (AABB, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   bbox_min: [x, y] of min corner, bbox_max: [x, y] of max corner, points: array of points, num_points: number of points, contains: output array indicating if each point is contained within the bounding box
// bounds: bbox_min and bbox_max are valid 2D AABB bounds. points and contains have sufficient space for all elements.
// launch: grid-stride loop over points

__device__ bool is_point_in_bbox(float2 bbox_min, float2 bbox_max, float2 point) {
    return point.x >= bbox_min.x && point.x <= bbox_max.x &&
           point.y >= bbox_min.y && point.y <= bbox_max.y;
}

extern "C" __global__ void kernel_entry(float2* bbox_min, float2* bbox_max, float2* points, int num_points, bool* contains) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_points) {
        float2 point = points[index];
        contains[index] = is_point_in_bbox(*bbox_min, *bbox_max, point);
    }
}
