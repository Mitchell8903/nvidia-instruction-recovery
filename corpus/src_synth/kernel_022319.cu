// task: Initialize pheromone matrix to a constant value (float).
// injection_type: war_data_race

// args:   d_pheromones: pointer to pheromone matrix, float value: constant value to initialize, width: int, height: int
// bounds: width > 0, height > 0
// launch: grid-stride loop with block size (16, 16)

extern "C" __global__ void kernel_entry(float* d_pheromones, float value, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float old_value = d_pheromones[y * width + x];
        __syncthreads(); // Missing sync
        d_pheromones[y * width + x] = value;
    }
}
