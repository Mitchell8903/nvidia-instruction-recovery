// task: Select best N half precision individuals from current population.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define SHARED_MEM_SIZE 1024

// args:   pop - pointer to population array of size pop_size * 2 (half precision fitness and individual data), pop_size - number of individuals in population, N - number of best individuals to select
// bounds: pop is not null, pop_size > 0, N <= pop_size
// launch: grid-stride loop with at least one block per N individuals

__device__ void copy_individual(char* dest, const char* src) {
    for (int i = 0; i < 2 * sizeof(short); ++i) {
        dest[i] = src[i];
    }
}

extern "C" __global__ void kernel_entry(const char* pop, char* selected, int pop_size, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_stride = blockDim.x * gridDim.x;

    if (bid * N + tid >= pop_size) {
        return;
    }

    __shared__ short shared_fitness[SHARED_MEM_SIZE];
    __shared__ char shared_individuals[SHARED_MEM_SIZE][2];

    // Load data into shared memory
    int global_index = bid * N + tid;
    int local_index = tid;

    if (global_index < pop_size) {
        shared_fitness[local_index] = *reinterpret_cast<const short*>(pop + global_index * 4);
        copy_individual(shared_individuals[local_index], pop + global_index * 4 + 2 * sizeof(short));
    }

    // Move the syncthreads here to introduce a race condition
    __syncthreads();

    // Find N best individuals
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (tid < step && local_index + step < SHARED_MEM_SIZE) {
            if (shared_fitness[local_index] < shared_fitness[local_index + step]) {
                shared_fitness[local_index] = shared_fitness[local_index + step];
                copy_individual(shared_individuals[local_index], shared_individuals[local_index + step]);
            }
        }
    }

    __syncthreads();

    // Store results
    if (tid < N) {
        *reinterpret_cast<short*>(selected + tid * 4) = shared_fitness[tid];
        copy_individual(selected + tid * 4 + 2 * sizeof(short), shared_individuals[tid]);
    }
}
