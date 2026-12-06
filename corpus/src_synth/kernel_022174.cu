// task: Select parents for a steady-state GA, identifying worst N and best N for replacement.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* fitness - array of fitness scores, size = population_size
// bounds: population_size > 2*N, N >= 1
// launch: gridDim.x * blockDim.x >= population_size

__device__ __forceinline__
int selectParent(float* fitness, int population_size) {
    extern __shared__ float sharedFitness[];
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + tid;

    if (pid < population_size) {
        sharedFitness[tid] = fitness[pid];
    } else {
        sharedFitness[tid] = -1.0f; // Dummy value for out-of-bounds indices
    }
    __syncthreads();

    int parentIndex = tid;
    float minFitness = sharedFitness[tid];
    if (tid < blockDim.x) {  // Introduce barrier divergence by checking thread index
        for (int i = 1; i < blockDim.x; ++i) {
            if (sharedFitness[i] < minFitness) {
                minFitness = sharedFitness[i];
                parentIndex = i;
            }
        }
    }

    return parentIndex;
}

extern "C" __global__ void kernel_entry(float* fitness, float* worstN, float* bestN, int population_size, int N) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + tid;

    if (pid < 2*N) {
        int parentIndex = selectParent(fitness, population_size);
        if (pid < N) {
            worstN[pid] = fitness[parentIndex];
        } else {
            bestN[pid - N] = fitness[parentIndex];
        }
    }
}
