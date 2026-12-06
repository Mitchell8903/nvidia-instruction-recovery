// task: Apply creep mutation for int population (increment/decrement by small value).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pop (int*): population to mutate, size (int): number of elements in population, step (int): mutation step size
// bounds: size > 0, pop[i] is a valid int for all i
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(int* pop, int size, int step) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform creep mutation
    __syncthreads();  // Removed to introduce WAR race
    pop[idx] += __ldg(&pop[idx]) > 0 ? step : -step;
}
