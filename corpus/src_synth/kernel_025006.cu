// task: DBSCAN: Query grid cells for `epsilon`-neighbors for float points
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - pointer to an array of float points; N - number of points; eps - epsilon value for neighbors; minPts - minimum number of points to form a cluster; gridDim.x and blockDim.x - dimensions of the grid and block respectively
// bounds: N >= 0, eps > 0, minPts > 1, gridDim.x * blockDim.x >= N (enough threads per point)
// launch: each thread handles one point

__device__ int countNeighbors(float* points, float eps, long long idx, int N) {
    int neighborCount = 0;
    for (long long i = 0; i < N; ++i) {
        if (idx == i) continue;
        float dx = points[4 * idx] - points[4 * i];
        float dy = points[4 * idx + 1] - points[4 * i + 1];
        float dz = points[4 * idx + 2] - points[4 * i + 2];
        if (dx * dx + dy * dy + dz * dz <= eps * eps) {
            ++neighborCount;
        }
    }
    return neighborCount;
}

extern "C" __global__ void kernel_entry(float* points, char* labels, float eps, int minPts, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    labels[idx] = -1; // Unvisited

    int neighborCount = countNeighbors(points, eps, idx, N);
    if (neighborCount < minPts) {
        labels[idx] = 0; // Noise point
        return;
    }

    labels[idx] = idx + 1; // Point is a core point

    for (long long i = 0; i < N; ++i) {
        if (idx == i) continue;
        float dx = points[4 * idx] - points[4 * i];
        float dy = points[4 * idx + 1] - points[4 * i + 1];
        float dz = points[4 * idx + 2] - points[4 * i + 2];
        if (dx * dx + dy * dy + dz * dz <= eps * eps) {
            long long neighborIdx = i;
            while (labels[neighborIdx] == -1) { // Expand cluster
                labels[neighborIdx] = idx + 1; // WAW race: multiple threads can write to this same address without coordination
                int count = countNeighbors(points, eps, neighborIdx, N);
                if (count >= minPts) {
                    for (long long j = 0; j < N; ++j) {
                        if (neighborIdx == j) continue;
                        float dx2 = points[4 * neighborIdx] - points[4 * j];
                        float dy2 = points[4 * neighborIdx + 1] - points[4 * j + 1];
                        float dz2 = points[4 * neighborIdx + 2] - points[4 * j + 2];
                        if (dx2 * dx2 + dy2 * dy2 + dz2 * dz2 <= eps * eps) {
                            if (labels[j] == -1) {
                                labels[j] = idx + 1; // Add to cluster
                                neighborIdx = j;
                                break;
                            }
                        }
                    }
                } else {
                    neighborIdx = i; // Stop expansion
                }
            }
        }
    }
}
