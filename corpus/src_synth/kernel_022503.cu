// task: Update a block of pheromone matrix entries using tiled memory access (float).
// injection_type: oob_read

// args:   pheromones - pointer to pheromone matrix (float), size - dimensions of the matrix (int)
// bounds: 0 <= i < size, 0 <= j < size
// launch: gridDim.x * blockDim.x >= size and gridDim.y * blockDim.y >= size

extern "C" __global__ void kernel_entry(float* pheromones, int size) {
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int bid = blockIdx.x + blockIdx.y * gridDim.x;

    float local_pheromone = 0.0f;

    for (int row = bid; row <= size; row += gridDim.x * blockDim.x) { // Change here
        for (int col = tid; col < size; col += blockDim.x * blockDim.y) {
            // Bounds check
            if (row >= size || col >= size) continue;

            // Access pheromone matrix with tiled memory access
            local_pheromone += pheromones[row * size + col];
        }
    }

    // Accumulate results in shared memory and write back
    extern __shared__ float smem[];
    int smem_index = threadIdx.x + threadIdx.y * blockDim.x;
    smem[smem_index] = local_pheromone;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smem[smem_index] += smem[smem_index + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        pheromones[bid * size + tid] = smem[smem_index];
    }
}
