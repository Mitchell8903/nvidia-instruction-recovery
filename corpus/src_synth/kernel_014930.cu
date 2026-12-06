// task: Calculate distance to closest approach for track pairs (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   track1_pos: Positions of the first track's points (double)
//         track2_pos: Positions of the second track's points (double)
//         n_points1: Number of points in the first track (int)
//         n_points2: Number of points in the second track (int)
// bounds: n_points1 and n_points2 are positive
// launch: gridDim.x * blockDim.x >= n_points1, gridDim.y * blockDim.y >= n_points2

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(const double* track1_pos, const double* track2_pos, int n_points1, int n_points2, double* closest_dist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points1) return;

    double min_dist = __FLT_MAX__;
    for (int j = 0; j < n_points2; ++j) {
        double d = distance(track1_pos[idx * 3], track1_pos[idx * 3 + 1], track1_pos[idx * 3 + 2],
                            track2_pos[j * 3], track2_pos[j * 3 + 1], track2_pos[j * 3 + 2]);
        if (d < min_dist) {
            min_dist = d;
        }
    }

    __shared__ double shared_min[512];
    int tid = threadIdx.x;
    shared_min[tid] = min_dist;

    // Removed the synchronization barrier here
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) {
    //         shared_min[tid] = fmin(shared_min[tid], shared_min[tid + s]);
    //     }
    //     __syncthreads();
    // }

    if (tid == 0) {
        closest_dist[blockIdx.x * blockDim.x / 512] = shared_min[0];
    }
}
