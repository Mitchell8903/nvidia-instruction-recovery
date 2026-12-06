// task: Apply one-point crossover for int population stored in shared memory.
// injection_type: divergent_thread

// args:   pop: pointer to int population, N: population size, parent1_idx: index of first parent, parent2_idx: index of second parent
// bounds: 0 <= N < 65536, 0 <= parent1_idx < N, 0 <= parent2_idx < N
// launch: grid-stride loop with (N+blockSize-1)/blockSize blocks and blockSize threads per block

#include <cuda_runtime.h>

__device__ void swap(int &a, int &b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int *pop, int N, int parent1_idx, int parent2_idx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;  // Bounds check

    // Ensure each thread has unique access to shared memory
    __shared__ int s_pop[512];
    s_pop[threadIdx.x] = pop[idx];
    __syncthreads();

    // Perform one-point crossover
    if (threadIdx.x < parent1_idx) {
        swap(s_pop[0], s_pop[N/2]);
    } else if (threadIdx.x < parent2_idx) {
        swap(s_pop[N/2], s_pop[0]);
    }

    __syncthreads();

    // Write back to global memory
    pop[idx] = s_pop[threadIdx.x];
}
