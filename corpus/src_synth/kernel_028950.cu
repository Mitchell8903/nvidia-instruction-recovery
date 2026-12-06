// task: Point cloud removal of points within bounding box (float, in-place compaction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: float*, number of points to process: int, bounds_min: float3, bounds_max: float3
// bounds: points is a valid pointer; number of points > 0; bounds_min and bounds_max define a valid bounding box
// launch: grid-stride loop with each thread processing one point

__device__ bool inside_bounds(float3 point, float3 min, float3 max) {
    return (point.x >= min.x && point.x <= max.x &&
            point.y >= min.y && point.y <= max.y &&
            point.z >= min.z && point.z <= max.z);
}

extern "C" __global__ void kernel_entry(float* points, int num_points, float3 bounds_min, float3 bounds_max) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < static_cast<long long>(num_points)) {
        float3 point = {points[tid * 3], points[tid * 3 + 1], points[tid * 3 + 2]};
        if (!inside_bounds(point, bounds_min, bounds_max)) {
            // Compaction: move the last valid point to the current position
            long long dest = atomicAdd(&num_points, -1);
            if (dest > tid) {
                points[tid * 3] = points[dest * 3];
                points[tid * 3 + 1] = points[dest * 3 + 1];
                points[tid * 3 + 2] = points[dest * 3 + 2];
            }
        } else {
            // If the point is inside bounds, leave it as is
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        }
    }
}
