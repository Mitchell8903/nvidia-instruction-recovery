// task: Select parents for crossover from a float population based on fitness ranks.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pop (float): The population array.
//         fitness (int): The fitness rank of each individual in the population.
//         num_parents (int): The number of parents to select.
// bounds: 0 <= i < pop_size for all elements in pop and fitness.
// launch: blockIdx.x * blockDim.x + threadIdx.x must be less than num_parents.

__device__ int binary_search(float* pop, int left, int right, float target) {
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (pop[mid] < target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(float* pop, int* fitness, float* parents, int num_parents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_parents) {
        return;
    }

    int parent_idx = binary_search(pop, 0, num_parents - 1, fitness[idx]);
    parents[idx] = pop[parent_idx]; // OOB read: use `parent_idx + 1`
}
