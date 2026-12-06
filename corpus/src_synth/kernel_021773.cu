// task: Crossover two GP trees at specific, pre-determined points.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   parent1: pointer to the first GP tree node
//         parent2: pointer to the second GP tree node
//         crossoverPoint1: index of the node in parent1 where crossover starts
//         crossoverPoint2: index of the node in parent2 where crossover ends
// bounds: parent1 and parent2 must have at least max(crossoverPoint1, crossoverPoint2) nodes
// launch: kernel should be launched with grid size 1 and block size equal to the number of nodes in the larger tree

extern "C" __global__ void kernel_entry(char* parent1, char* parent2, int crossoverPoint1, int crossoverPoint2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max(crossoverPoint1, crossoverPoint2)) return;

    // Swap the order of the read and write operations
    char temp = parent2[idx];  // Read from parent2 first
    parent1[idx] = parent2[idx];  // Write to parent1
    parent2[idx] = temp;  // Write to parent2
}
