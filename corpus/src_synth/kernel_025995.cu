// task: Generate uniform doubles (0,1) with per-thread generator state stored in global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for random number generation
// bounds: seed must be a valid int
// launch: grid-stride loop over threads

__device__ double next_double(int* state) {
    *state = (*state * 1103515245 + 12345) % 2147483647;
    return static_cast<double>(*state) / 2147483647.0;
}

extern "C" __global__ void kernel_entry(int* seeds, double* outputs) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < gridDim.x * blockDim.x) { // Injected divergence
        seeds[tid] = seeds[tid]; // Ensure each thread has a unique seed
        for (int i = tid; i < gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) {
            outputs[i] = next_double(&seeds[i]);
        }
    }
    __syncthreads(); // Barrier causing divergence
}
