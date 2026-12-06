// task: Deduplicate a sorted array of 2D points (float2) with tolerance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_points: input sorted array of float2 points, n_points: number of points, d_result: output array for de-duplicated points, tol: distance tolerance
// bounds: d_points must be sorted by x-coordinate, d_result must have enough space to hold the deduplicated points
// launch: minimum grid size is 1 block with at least ceil(n_points / blockDim.x) threads

__device__ __forceinline__ float2 operator-(const float2& a, const float2& b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float dot(const float2& a, const float2& b) {
    return a.x * b.x + a.y * b.y;
}

__device__ __forceinline__ float length(const float2& v) {
    return sqrtf(dot(v, v));
}

extern "C" __global__ void kernel_entry(float2* d_points, int n_points, float2* d_result, float tol) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    __syncthreads(); // Moved here to introduce race
    d_result[0] = d_points[idx];
    int write_idx = 1;

    for (int i = idx + 1; i < n_points; ++i) {
        float2 diff = d_points[i] - d_points[idx];
        if (length(diff) > tol) {
            d_result[write_idx++] = d_points[i];
        }
    }

    __syncthreads();
}
