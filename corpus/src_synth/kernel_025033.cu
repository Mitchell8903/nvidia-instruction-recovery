// task: DBSCAN: Filter out core points that are already assigned to a cluster
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input data array of float
// bounds: points is not NULL, grid and block sizes are positive
// launch: 1D block, grid size determined by number of points

__device__ bool is_core_point(const float* points, long long idx, int point_count, float eps) {
    __shared__ float shared_points[256];
    int tid = threadIdx.x;
    if (idx < point_count && idx % blockDim.x == tid) {
        shared_points[tid] = points[idx];
    }
    __syncthreads();

    int count = 0;
    for (int i = 0; i <= blockDim.x; ++i) { // Out-of-bounds READ here
        if (idx != i * blockDim.x + tid && fabs(shared_points[i] - shared_points[tid]) <= eps) {
            ++count;
        }
    }
    return count >= min(7, point_count); // Min 3 for core, plus some buffer
}

extern "C" __global__ void kernel_entry(const float* points, bool* assigned, int point_count, float eps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < point_count && !assigned[idx]) {
        assigned[idx] = is_core_point(points, idx, point_count, eps);
    }
}
