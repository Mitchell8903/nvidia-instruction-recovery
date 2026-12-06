// task: Two point crossover on half chromosomes, converting to float for intermediate operations.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p1: input parent 1, p2: input parent 2, o: output child
// bounds: p1, p2 have at least n/2 elements each, o has at least n elements
// launch: gridDim.x * blockDim.x >= n / 2

extern "C" __global__ void kernel_entry(char* p1, char* p2, char* o) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x) {
        char c1 = p1[idx];
        char c2 = p2[idx];
        // Convert to float for intermediate operations
        float f1 = static_cast<float>(c1);
        float f2 = static_cast<float>(c2);

        // Perform half-chromosome crossover
        if (threadIdx.x < blockDim.x / 2) {
            o[idx] = static_cast<char>((f1 + f2) / 2.0f); // Non-atomic write
        } else {
            o[idx] = static_cast<char>((f1 * 0.75f + f2 * 0.25f)); // Non-atomic write
        }
    }
}
