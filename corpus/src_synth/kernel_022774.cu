// task: Evaluate binary string matching fitness (int) for binary particles.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: char* - pointer to the input binary string
// bounds: input_size is at least 1 and less than or equal to 1024
// launch: grid stride loop with block size of 256

extern "C" __global__ void kernel_entry(const char* input, int input_size, int* fitness) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long global_idx = (long long)bid * blockDim.x + tid;

    if (global_idx >= input_size) {
        return;
    }

    // Initialize shared memory
    __shared__ char shared_input[256];
    shared_input[tid] = input[global_idx];
    __syncthreads();

    // Calculate fitness for the current particle
    int local_fitness = 0;
    for (int i = tid; i < 8; ++i) {
        if ((shared_input[i] & 1) != (i % 2)) {
            ++local_fitness;
        }
    }

    // Write result to global memory
    fitness[global_idx] = local_fitness + tid;  // Injected WAW data race here
}
