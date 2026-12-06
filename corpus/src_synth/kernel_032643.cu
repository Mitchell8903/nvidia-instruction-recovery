// task: DBSCAN density-reachable points (int, k-NN query, batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* points - input data (x,y,z), int* labels - output labels, float epsilon - neighborhood radius, int minPoints - minimum number of points in a cluster, int n - number of points
// bounds: 0 <= point indices < n, 0 <= label indices < n
// launch: grid stride loop, each block processes points independently

extern "C" __global__ void kernel_entry(float* points, int* labels, float epsilon, int minPoints, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    labels[idx] = -1; // Unvisited initially

    int corePointCount = 0;
    for (int j = 0; j < n; ++j) {
        if (labels[j] != -1) continue;

        float dx = points[3 * idx + 0] - points[3 * j + 0];
        float dy = points[3 * idx + 1] - points[3 * j + 1];
        float dz = points[3 * idx + 2] - points[3 * j + 2];

        if (dx * dx + dy * dy + dz * dz <= epsilon * epsilon) {
            labels[j] = 0; // Mark as unprocessed neighbor
            ++corePointCount;
        }
    }

    __syncthreads(); // Missing sync point

    if (corePointCount >= minPoints) {
        labels[idx] = idx; // Assign cluster label
        for (int j = 0; j < n; ++j) {
            if (labels[j] == -1 || labels[j] != idx) continue;

            float dx = points[3 * idx + 0] - points[3 * j + 0];
            float dy = points[3 * idx + 1] - points[3 * j + 1];
            float dz = points[3 * idx + 2] - points[3 * j + 2];

            if (dx * dx + dy * dy + dz * dz <= epsilon * epsilon) {
                labels[j] = idx; // Assign cluster label
            }
        }
    }
}
