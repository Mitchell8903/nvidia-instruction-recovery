// task: Update pheromone trails with evaporation and deposit for half precision.
// injection_type: safe

// args:   float *pheromones - Pheromone trail array, shared memory float *evaporation_rates - Evaporation rate array, global memory int *indices - Indices for pheromone update, global memory int n - Number of elements to update, shared memory float *deposits - Deposit rates, global memory
// bounds: n > 0, indices[i] is valid index in [0, n-1]
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float *pheromones, const float *evaporation_rates, int *indices, int n, const float *deposits) {
    extern __shared__ float shared_pheromones[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        shared_pheromones[tid] = pheromones[indices[gid]];
        __syncthreads();

        if (tid == 0) {
            float total_deposit = 0.0f;
            for (int i = 0; i < blockDim.x; ++i) {
                total_deposit += deposits[i];
            }
            shared_pheromones[tid] *= 1.0f - evaporation_rates[indices[gid]];
            shared_pheromones[tid] += total_deposit;
        }
        __syncthreads();

        pheromones[indices[gid]] = shared_pheromones[tid];
    }
}
