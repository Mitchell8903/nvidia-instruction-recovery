// task: Evaluate fitness of float chromosomes, where evaluation requires a small shared memory buffer per thread block.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   chroms - input array of chromosome data (float)
// bounds: chroms[0] is population size N, chroms[N*2:N*4] are fitness coefficients a_i, b_i, c_i
// launch: grid stride loop with dynamic shared memory allocation
extern "C" __global__ void kernel_entry(float *chroms) {
    const int thread_idx = threadIdx.x;
    const int block_idx = blockIdx.x;
    const int num_threads = blockDim.x;

    // Load shared memory buffer for fitness coefficients
    extern __shared__ float s_a;
    extern __shared__ float s_b;
    extern __shared__ float s_c;
    
    if (thread_idx < 3) {
        s_a = chroms[blockIdx.x * 3 + thread_idx];
        s_b = chroms[blockIdx.x * 3 + 3 + thread_idx];
        s_c = chroms[blockIdx.x * 3 + 6 + thread_idx];
    }
    
    // Load chromosome data
    const int pop_size = static_cast<int>(chroms[0]);
    float fitness = 0.0f;
    for (int i = thread_idx; i < pop_size; i += num_threads) {
        const float x = chroms[i + 1];
        fitness += s_a * x * x + s_b * x + s_c;
    }

    // Reduce the fitness values across threads
    __shared__ float s_fitness[256];
    s_fitness[thread_idx] = fitness;
    for (int stride = num_threads / 2; stride > 0; stride /= 2) {
        if (thread_idx < stride) {
            s_fitness[thread_idx] += s_fitness[thread_idx + stride];
        }
    }

    __syncthreads();

    // Write the result to global memory
    if (thread_idx == 0) {
        chroms[blockIdx.x * 3 + pop_size + block_idx] = s_fitness[0];
    }
}
