// task: Cache collision data for persistent contacts (float3 contact_points, float3 normal, float penetration_depth, int frames_persisted)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   contact_points[3]: [0] = point1, [1] = point2, [2] = point3
// bounds: None
// launch: grid-stride loop over all points

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

__device__ void cache_collision_data(float3* contact_points, float3 normal, float penetration_depth, int frames_persisted, float3* output_buffer, int* frame_count) {
    long long point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id < 3) {
        output_buffer[point_id].x = contact_points[point_id].x;
        output_buffer[point_id].y = contact_points[point_id].y;
        output_buffer[point_id].z = contact_points[point_id].z;

        // Ensure all data is written before proceeding
        if (threadIdx.x == 0) {
            frame_count[blockIdx.x] = frames_persisted;
        }
    }
}

extern "C" __global__ void kernel_entry(float3* contact_points, float3 normal, float penetration_depth, int frames_persisted, float3* output_buffer, int* frame_count) {
    cache_collision_data(contact_points, normal, penetration_depth, frames_persisted, output_buffer, frame_count);
}
