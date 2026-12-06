// task: Compute center of mass for each segment of a point cloud (float3, atomicAdd to per-segment sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input point cloud as float3*, num_points - int, segment_ids - int*, segment_count - int*
// bounds: points array is at least num_points elements long; segment_ids is at least num_points elements long; segment_count is positive
// launch: 1D block with blockDim.x threads, gridDim.x * blockDim.x >= num_points

extern "C" __global__ void kernel_entry(float3* points, int num_points, int* segment_ids, float4* sums_and_counts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    int segment_id = segment_ids[idx];
    long long offset = static_cast<long long>(segment_id) * 16; // Each segment uses 16 bytes in shared memory

    __shared__ float4 shared_sum_and_count[256]; // Ensure this is at least blockDim.x/8 elements
    if (threadIdx.x < 256) {
        shared_sum_and_count[threadIdx.x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    float3 point = points[idx];
    atomicAdd(&shared_sum_and_count[segment_id].x, point.x);
    atomicAdd(&shared_sum_and_count[segment_id].y, point.y);
    atomicAdd(&shared_sum_and_count[segment_id].z, point.z);
    atomicAdd(&shared_sum_and_count[segment_id].w, 1.0f);

    // Removed the syncthreads here to introduce WAR data race
    if (threadIdx.x == 0) {
        sums_and_counts[offset] = shared_sum_and_count[segment_id];
    }
}
