// task: Update live points for nested sampling with warp-level comparisons (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: array of live points, n_points: number of live points, threshold: float threshold for comparison
// bounds: n_points > 0, points must be allocated and valid for n_points elements
// launch: 1 block, at least n_points threads

extern "C" __global__ void kernel_entry(float* points, int n_points, float threshold) {
    int idx = threadIdx.x;
    if (idx >= n_points) return;

    // Read point value from global memory
    float point_value = points[idx];

    // Warp-level comparison
    int warp_id = idx / 32;
    __shared__ float shared_points[32];
    shared_points[threadIdx.x % 32] = point_value;
    // Removed __syncthreads()

    if (threadIdx.x < 16) {
        for (int offset = 8; offset > 0; offset /= 2) {
            __syncthreads();
            if (threadIdx.x + offset < 16) {
                if (shared_points[threadIdx.x] < shared_points[threadIdx.x + offset]) {
                    float temp = shared_points[threadIdx.x];
                    shared_points[threadIdx.x] = shared_points[threadIdx.x + offset];
                    shared_points[threadIdx.x + offset] = temp;
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        shared_points[0] = point_value;
        points[idx] = shared_points[0] > threshold ? shared_points[0] : threshold;
    }
}
