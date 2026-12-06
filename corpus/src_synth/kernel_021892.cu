// task: Mutate int individuals and apply a repair function in the same kernel.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* individuals - pointer to the array of individuals
// bounds: individuals is at least gridDim.x * blockDim.x elements in size
// launch: can be launched with any grid and block size, assumes each thread processes one individual

extern "C" __global__ void kernel_entry(int* individuals) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Apply repair function to ensure bounds are maintained
    if (individuals[idx] < 0) {
        individuals[idx] = 0;
    } else if (individuals[idx] > 255) { // Assuming bounds are 0-255
        individuals[idx] = 255;
    }

    // Perform mutation on the individual
    individuals[idx] += 1; // Example mutation: increment each individual by 1
}
