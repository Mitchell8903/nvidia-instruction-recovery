// task: Reset all ant's visited lists and current positions (int).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ants: pointer to array of ants, numAnts: number of ants
// bounds: ants is a valid pointer to an array of numAnts elements
// launch: grid size is 1, block size is (numAnts + 255) / 256

extern "C" __global__ void kernel_entry(int* ants, int numAnts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numAnts) {
        // Reset visited list and current position
        ants[idx] = -1;  // Assuming -1 indicates unvisited
    }
}
