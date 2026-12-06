// task: Perform rank selection for double fitness, utilizing a global rank array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* fitness, int num_items, double rank_threshold, int* selected_indices
// bounds: fitness is a valid array of length num_items; rank_threshold is within the range of [0, 1]
// launch: at least one block with at least one thread

extern "C" __global__ void kernel_entry(double* fitness, int num_items, double rank_threshold, int* selected_indices) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_items) return;

    // Ensure shared memory is initialized
    __shared__ double shared_fitness[256];
    shared_fitness[threadIdx.x] = fitness[tid];
    __syncthreads();

    // Perform rank selection
    int count = 0;
    for (int i = 0; i < num_items; ++i) {
        if (shared_fitness[i % blockDim.x] >= rank_threshold * fitness[tid]) {
            selected_indices[count++] = tid;
        }
    }

    // Ensure all threads have finished writing to selected_indices
    __syncthreads();

    // Write the count of selected indices back to shared memory for later reduction
    shared_fitness[threadIdx.x] = count;
    __syncthreads();

    // Perform final reduction in shared memory to determine total count of selected indices
    if (blockDim.x >= 512) { if (threadIdx.x < 256) { shared_fitness[threadIdx.x] += shared_fitness[threadIdx.x + 256]; } __syncthreads(); }
    if (blockDim.x >= 256) { if (threadIdx.x < 128) { shared_fitness[threadIdx.x] += shared_fitness[threadIdx.x + 128]; } __syncthreads(); }
    if (blockDim.x >= 128) { if (threadIdx.x < 64) { shared_fitness[threadIdx.x] += shared_fitness[threadIdx.x + 64]; } __syncthreads(); }
    if (blockDim.x >= 64) { if (threadIdx.x < 32) { shared_fitness[threadIdx.x] += shared_fitness[threadIdx.x + 32]; } __syncthreads(); }
    if (blockDim.x >= 32) { if (threadIdx.x < 16) { shared_fitness[threadIdx.x] += shared_fitness[threadIdx.x + 16]; } __syncthreads(); }
    if (blockDim.x >= 16) { if (threadIdx.x < 8) { shared_fitness[threadIdx.x] += shared_fitness[threadIdx.x + 8]; } __syncthreads(); }
    if (blockDim.x >= 8) { if (threadIdx.x < 4) { shared_fitness[threadIdx.x] += shared_fitness[threadIdx.x + 4]; } __syncthreads(); }
    if (blockDim.x >= 4) { if (threadIdx.x < 2) { shared_fitness[threadIdx.x] += shared_fitness[threadIdx.x + 2]; } __syncthreads(); }
    if (blockDim.x >= 2) { if (threadIdx.x < 1) { shared_fitness[0] += shared_fitness[1]; } __syncthreads(); }

    // Write the total count of selected indices to global memory
    if (tid == 0) {
        selected_indices[num_items] = static_cast<int>(shared_fitness[0]);
    }
}
