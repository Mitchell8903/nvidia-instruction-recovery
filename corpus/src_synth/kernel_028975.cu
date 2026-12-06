// task: Query 2D grid index for point cloud (int, neighbor search in 2D projection)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - pointer to 2D array of points [x, y]
//         radius - max distance from query point to consider as neighbor
//         neighbors - output buffer for indices of neighbors
// bounds: points is a valid 2D array with dimensions width x height
// launch: gridDim.x == gridDim.y == ceil(width / blockDim.x), blockIdx.x * blockDim.x + threadIdx.x < width, blockIdx.y * blockDim.y + threadIdx.y < height

__device__ float distance(int x1, int y1, int x2, int y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(int* points, float radius, int* neighbors) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;

    __shared__ float sharedDist[16][16];
    sharedDist[threadIdx.y][threadIdx.x] = -1.0f; // Initialize with a non-neighbor value

    int neighborCount = 0;
    for (int i = x - 1; i <= x + 1; ++i) {
        for (int j = y - 1; j <= y + 1; ++j) {
            if (i >= 0 && i < width && j >= 0 && j < height) {
                sharedDist[threadIdx.y][threadIdx.x] = distance(points[i * 2], points[i * 2 + 1], points[j * 2], points[j * 2 + 1]);
            }
        }
    }

    // Removed __syncthreads() here to introduce a RAW race
    // for (int i = 0; i < 3; ++i) {
    //     for (int j = 0; j < 3; ++j) {
    //         if (sharedDist[i][j] >= 0.0f && sharedDist[i][j] <= radius) {
    //             neighbors[neighborCount++] = y * width + x;
    //         }
    //     }
    // }

    __syncthreads();

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (sharedDist[i][j] >= 0.0f && sharedDist[i][j] <= radius) {
                neighbors[neighborCount++] = y * width + x;
            }
        }
    }

    __syncthreads();
}
