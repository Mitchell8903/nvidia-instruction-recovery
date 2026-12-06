// task: Evaluate 2D potential field for reward shaping (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_dim: dimensions of the 2D grid
// bounds: grid_dim.x and grid_dim.y are positive integers
// launch: any valid grid/block configuration

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* potential_field, const int* grid_dim) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_dim[0] || y >= grid_dim[1]) return;

    float sum = 0.0f;
    const int num_sources = 3;
    float sources[num_sources][2] = { {50.0f, 50.0f}, {150.0f, 150.0f}, {250.0f, 250.0f} };
    float strengths[num_sources] = { 100.0f, 200.0f, 300.0f };

    for (int i = 0; i < num_sources; ++i) {
        sum += strengths[i] / distance(x, y, sources[i][0], sources[i][1]);
    }

    potential_field[x + y * grid_dim[0]] = sum;
}
