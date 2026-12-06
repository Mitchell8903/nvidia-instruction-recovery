// task: Generate neighbor list with explicit 1-2, 1-3, 1-4 exclusions (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points: input array of particle positions, n_points: number of particles
// bounds: 0 <= i < n_points for all indices
// launch: grid-stride loop over points

__device__ int distance(int x1, int y1, int z1, int x2, int y2, int z2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2);
}

extern "C" __global__ void kernel_entry(const int* points, const int n_points, int* neighbor_list, int* excluded_pairs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points * n_points) return;

    int i = idx / n_points;
    int j = idx % n_points;

    // Exclude 1-2, 1-3, 1-4
    if ((i == 0 && j == 1) || (i == 0 && j == 2) || (i == 0 && j == 3)) return;

    int dist = distance(points[i * 3], points[i * 3 + 1], points[i * 3 + 2],
                       points[j * 3], points[j * 3 + 1], points[j * 3 + 2]);

    if (dist < 10) { // Example threshold
        neighbor_list[atomicAdd(neighbor_list, 1)] = j; // Removed atomicAdd from the index
    }
}
