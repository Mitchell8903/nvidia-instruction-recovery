// task: Perform selection that preserves diversity, using a crowded-distance metric (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pop (population of individuals as char pointers), dists (crowded distances as floats), size (population size), topk (number of individuals to select)
// bounds: pop and dists are valid pointers, size > 0, topk <= size
// launch: grid-stride loop, one block per individual

extern "C" __global__ void kernel_entry(char* __restrict__ pop, float* __restrict__ dists, int size, int topk) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize shared memory
    extern __shared__ float s_dists[];
    s_dists[threadIdx.x] = dists[idx];
    __syncthreads();

    // Perform grid-stride loop for selection
    int best_idx = idx;
    float min_dist = s_dists[threadIdx.x];
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx + stride; i < size; i += stride) {
        if (s_dists[i] < min_dist) {
            min_dist = s_dists[i];
            best_idx = i;
        }
    }

    // Write the selected individual to the output
    pop[topk * blockIdx.x] = pop[best_idx];
}
