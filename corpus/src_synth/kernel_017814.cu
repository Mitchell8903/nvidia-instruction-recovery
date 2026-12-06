// task: Fuse obstacle detection and path cost calculation (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   obstacles: input float array indicating obstacle presence; 0 for clear, >0 for occupied
//         costs: output float array to store calculated path costs
//         width: width of the grid in units
//         height: height of the grid in units
// bounds: obstacles and costs are [0, width*height-1], width and height are positive
// launch: 1D launch with block size 256, sufficient global memory for obstacles and costs

__device__ float calculate_cost(float obstacle_value) {
    return obstacle_value > 0 ? 1.0f : 0.0f; // simple cost calculation based on obstacle presence
}

extern "C" __global__ void kernel_entry(const float* obstacles, float* costs, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        // Bounds check for neighboring indices
        float cost = 0.0f;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue; // skip the current cell

                int nx = x + dx;
                int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    cost += calculate_cost(obstacles[ny * width + nx]);
                } else {
                    cost += 1.0f; // boundary cost
                }
            }
        }

        costs[idx] = cost;
    }
}
