// task: Project point cloud onto a sphere (float3, normalize coordinates to unit vector)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input float3 array of point cloud
// bounds: points is not null, points[i] is within [-1000, 1000]
// launch: one block per point

__device__ float3 normalize(float3 p) {
    float norm = sqrtf(p.x * p.x + p.y * p.y + p.z * p.z);
    return make_float3(p.x / norm, p.y / norm, p.z / norm);
}

extern "C" __global__ void kernel_entry(float3* points, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float3 point = points[idx]; // Read
    __syncthreads(); // Missing barrier here
    points[idx] = normalize(point); // Write
}
