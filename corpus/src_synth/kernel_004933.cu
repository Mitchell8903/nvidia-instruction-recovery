// task: Cooperative group K-D tree traversal for nearest neighbor `float3`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* points - array of 3D points (N floats)
// bounds: N > 0, grid/block size constraints not specified
// launch: Grid-stride loop; no assumptions on block size

extern "C" __global__ void kernel_entry(float* points, float* query, float* result, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    float3 q = {query[3*tid], query[3*tid+1], query[3*tid+2]};
    float min_dist = __FLT_MAX__;
    int min_idx = -1;

    for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
        float3 p = {points[3*i], points[3*i+1], points[3*i+2]};
        float dist = __fmaf_rn(p.x - q.x, p.x - q.x, __fmaf_rn(p.y - q.y, p.y - q.y, (p.z - q.z) * (p.z - q.z)));
        if (dist < min_dist) {
            min_dist = dist;
            min_idx = i; // Removed syncthreads here
        }
    }

    __syncthreads(); // Added syncthreads here

    if (tid == 0) {
        result[3*blockIdx.x] = points[3*min_idx];
        result[3*blockIdx.x+1] = points[3*min_idx+1];
        result[3*blockIdx.x+2] = points[3*min_idx+2];
    }
}
