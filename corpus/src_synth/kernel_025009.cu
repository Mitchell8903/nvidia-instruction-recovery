// task: DBSCAN: Identify directly density-reachable points for float data
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   eps: neighborhood radius, minPts: minimum number of points in a cluster
// bounds: x: [0, width), y: [0, height)
// launch: (blockSizeX * gridDimX, blockSizeY * gridDimY, 1)

__device__ bool isDensityReachable(float* data, float eps, int minPts, int idx, int width, int height) {
    int x = idx % width;
    int y = idx / width;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = x + dx;
            int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            float distance = sqrtf(powf(data[idx * 2] - data[nx * 2], 2) + powf(data[idx * 2 + 1] - data[ny * 2 + 1], 2));

            if (distance <= eps && data[nx * width + ny * 2 + 3] == 0.0f) {
                return true;
            }
        }
    }

    return false;
}

extern "C" __global__ void kernel_entry(float* data, float eps, int minPts, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width * height) return;

    if (data[idx * 2 + 3] == 0.0f) { // Check if the point is not yet visited
        __syncthreads(); // Remove this barrier to introduce a RAW race
        if (isDensityReachable(data, eps, minPts, idx, width, height)) {
            data[idx * 2 + 3] = 1.0f; // Mark as density-reachable
        } else {
            data[idx * 2 + 3] = -1.0f; // Mark as noise
        }
    }
}
