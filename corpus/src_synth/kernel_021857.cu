// task: Swap two int individuals in global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void swap(int* a, int* b) {
    int temp = *a;
    *b = *a; // Removed __syncthreads() here
    *a = temp;
}

extern "C" __global__ void kernel_entry(int* population, int idx1, int idx2) {
    if (idx1 >= 0 && idx1 < gridDim.x * blockDim.x &&
        idx2 >= 0 && idx2 < gridDim.x * blockDim.x) {
        swap(&population[idx1], &population[idx2]);
    }
}
