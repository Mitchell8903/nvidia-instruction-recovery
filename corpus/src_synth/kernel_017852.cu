// task: Compute path cost based on time-varying obstacles (float, per-time-slice grid query).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* costGrid, float* obstacleGrid, int width, int height, int timeSlices) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        for (int t = 0; t < timeSlices; ++t) {
            long long index = ((long long)y * width + x) * timeSlices + t;
            float oldValue = costGrid[index]; // Read before write
            costGrid[index] += obstacleGrid[index];
        }
    }
}
