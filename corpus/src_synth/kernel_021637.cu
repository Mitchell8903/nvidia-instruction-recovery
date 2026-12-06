// task: Perform rank-based selection for int population, out-of-place.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   population: input int array, sorted in ascending order
// bounds: population size must be a multiple of blockDim.x
// launch: 1 block, grid size = (population size + blockDim.x - 1) / blockDim.x

__device__ void swap(int* a, int* b) {
    int temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(int* population, int n) {
    __shared__ int sharedPopulation[256];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        sharedPopulation[threadIdx.x] = population[idx];
    }
    __syncthreads();
    
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && (idx + stride) < n) {
            if (sharedPopulation[threadIdx.x] > sharedPopulation[threadIdx.x + stride]) {
                swap(&sharedPopulation[threadIdx.x], &sharedPopulation[threadIdx.x + stride]);
            }
        }
        __syncthreads();
    }
    
    population[idx] = threadIdx.x;  // Injected line causing WAW data race
}
