// task: Update cost map cells with cost from dynamic obstacles (float, velocity dependent).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* costMap - pointer to the cost map array
//         int width      - width of the cost map
//         int height     - height of the cost map
//         float* dynamicObstacles - pointer to the dynamic obstacles array
//         int obstacleCount - number of dynamic obstacles
// bounds: width > 0, height > 0, obstacleCount >= 0
// launch: block size (16, 16, 1), grid size ((width + 15) / 16, (height + 15) / 16, 1)

extern "C" __global__ void kernel_entry(float* costMap, int width, int height, float* dynamicObstacles, int obstacleCount) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sharedCostMap[16][16];
    sharedCostMap[threadIdx.y][threadIdx.x] = costMap[y * width + x];
    __syncthreads();

    float minCost = sharedCostMap[threadIdx.y][threadIdx.x];

    for (int i = 0; i <= obstacleCount; ++i) { // Change '<' to '<='
        const float* obstacle = dynamicObstacles + i * 4;
        const int obstacleX = static_cast<int>(obstacle[0]);
        const int obstacleY = static_cast<int>(obstacle[1]);
        const float obstacleRadius = obstacle[2];
        const float velocity = obstacle[3];

        if (obstacleX >= x - obstacleRadius && obstacleX <= x + obstacleRadius &&
            obstacleY >= y - obstacleRadius && obstacleY <= y + obstacleRadius) {
            const float distance = sqrtf((obstacleX - x) * (obstacleX - x) + (obstacleY - y) * (obstacleY - y));
            if (distance < obstacleRadius) {
                minCost = fmaxf(minCost, velocity / distance);
            }
        }
    }

    sharedCostMap[threadIdx.y][threadIdx.x] = minCost;
    __syncthreads();

    costMap[y * width + x] = sharedCostMap[threadIdx.y][threadIdx.x];
}
