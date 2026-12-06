// task: Deposit pheromone only on the globally best path (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pheromones: global array to deposit pheromones
// bounds: pheromones is a 2D array with dimensions [rows][cols]
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

__device__ float find_global_best(float* pheromones, int rows, int cols) {
    extern __shared__ float local_pheromones[];
    int tid = threadIdx.x;
    local_pheromones[tid] = pheromones[blockIdx.y * cols + blockIdx.x];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            local_pheromones[tid] = fmaxf(local_pheromones[tid], local_pheromones[tid + s]);
        __syncthreads();
    }

    if (tid == 0) {
        pheromones[blockIdx.y * cols + blockIdx.x] = local_pheromones[0];
    }
    return pheromones[blockIdx.y * cols + blockIdx.x];
}

extern "C" __global__ void kernel_entry(float* pheromones, int rows, int cols) {
    long long idx = blockIdx.y * cols + blockIdx.x;
    if (idx >= rows * cols)
        return;

    float global_best = find_global_best(pheromones, rows, cols);
    if (pheromones[idx] == global_best) {
        pheromones[idx] += 1.0f; // Deposit pheromone
    }
}
