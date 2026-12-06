// task: Swap mutation on float chromosomes, for a small number of pairs per chromosome.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pop_size - population size (int)
// bounds: pop_size > 0, each chromosome has at least 2 genes
// launch: gridDim.x * blockDim.x == pop_size

__device__ void swap(float& a, float& b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float* chromosomes, int pop_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (idx < pop_size) guard
    swap(chromosomes[idx * 2], chromosomes[idx * 2 + 1]);
}
