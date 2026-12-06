// task: Identify all triangles intersecting an inserted float point's bounding box
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points (device pointer to array of float3), num_points (int), triangles (device pointer to array of float3), num_triangles (int), query_point (float3), bounding_box_min (float3), bounding_box_max (float3)
// bounds: points and triangles are non-empty, bounding_box_min < bounding_box_max
// launch: grid-stride loop over triangles, shared memory for bounding box bounds

extern "C" __global__ void kernel_entry(const float3* points, int num_points, const float3* triangles, int num_triangles, const float3 query_point, const float3 bounding_box_min, const float3 bounding_box_max) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_triangles) return;

    __shared__ float3 shared_bounding_box[2];
    if (threadIdx.x == 0) {
        shared_bounding_box[0] = bounding_box_min;
        shared_bounding_box[1] = bounding_box_max;
    }
    // Remove the synchronization barrier to create a WAR race
    // __syncthreads();

    const float3& t1 = triangles[tid * 3 + 0];
    const float3& t2 = triangles[tid * 3 + 1];
    const float3& t3 = triangles[tid * 3 + 2];

    if (t1.x < shared_bounding_box[0].x || t1.x > shared_bounding_box[1].x ||
        t1.y < shared_bounding_box[0].y || t1.y > shared_bounding_box[1].y ||
        t1.z < shared_bounding_box[0].z || t1.z > shared_bounding_box[1].z ||
        t2.x < shared_bounding_box[0].x || t2.x > shared_bounding_box[1].x ||
        t2.y < shared_bounding_box[0].y || t2.y > shared_bounding_box[1].y ||
        t2.z < shared_bounding_box[0].z || t2.z > shared_bounding_box[1].z ||
        t3.x < shared_bounding_box[0].x || t3.x > shared_bounding_box[1].x ||
        t3.y < shared_bounding_box[0].y || t3.y > shared_bounding_box[1].y ||
        t3.z < shared_bounding_box[0].z || t3.z > shared_bounding_box[1].z) {
        return;
    }

    // Check if query point is inside the bounding box
    if (query_point.x >= shared_bounding_box[0].x && query_point.x <= shared_bounding_box[1].x &&
        query_point.y >= shared_bounding_box[0].y && query_point.y <= shared_bounding_box[1].y &&
        query_point.z >= shared_bounding_box[0].z && query_point.z <= shared_bounding_box[1].z) {
        // Perform triangle-ray intersection test here
    }
}
