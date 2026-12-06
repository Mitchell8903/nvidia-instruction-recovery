// task: Point cloud filtering by Z-range (float points)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: pointer to input point cloud, float3
//         out: pointer to output filtered point cloud, float3
//         z_min: minimum Z value for filtering, float
//         z_max: maximum Z value for filtering, float
// bounds: None (input and output pointers are assumed to be correctly allocated)
// launch: grid-stride loop, each thread processes one point

extern "C" __global__ void kernel_entry(float3* points, float3* out, float z_min, float z_max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_points = gridDim.x * blockDim.x;

    while (idx < num_points) {
        if (points[idx].z >= z_min && points[idx].z <= z_max) {
            out[idx] = points[idx];
        } else {
            out[idx].x = 0.0f;
            out[idx].y = 0.0f;
            out[idx].z = -1.0f; // marker for invalid point
        }
        idx += num_points;
    }

    __syncthreads(); // Add synchronization barrier after the write phase
}
