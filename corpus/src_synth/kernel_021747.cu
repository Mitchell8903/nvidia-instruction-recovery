// task: Sort float population based on non-dominated rank and crowding distance.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* population - input population to sort
// bounds: population size is a multiple of 16, each individual has 3 components (x, y, z)
// launch: grid-stride loop with block size 16

__device__ int compare(float& a, float& b) {
    if (a < b) return -1;
    else if (a > b) return 1;
    else return 0;
}

extern "C" __global__ void kernel_entry(float* population, int pop_size) {
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= pop_size) return;

    // Load data into shared memory
    shared[tid] = population[gid];

    // Sort each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int idx1 = tid * 3;
            int idx2 = (tid + s) * 3;
            if (compare(shared[idx1], shared[idx2]) > 0) {
                float tmp[3] = {shared[idx1], shared[idx1 + 1], shared[idx1 + 2]};
                shared[idx1] = shared[idx2];
                shared[idx1 + 1] = shared[idx2 + 1];
                shared[idx1 + 2] = shared[idx2 + 2];
                shared[idx2] = tmp[0];
                shared[idx2 + 1] = tmp[1];
                shared[idx2 + 2] = tmp[2];
            }
        }
    }

    // Write back sorted data
    population[gid] = shared[tid]; // Removed __syncthreads() here to introduce WAR race
}
