// task: Apply Heuristic Crossover for float population, out-of-place.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pop: pointer to input/output population
// bounds: pop must be allocated with sufficient space for 2n floats
// launch: n threads, 1 block

extern "C" __global__ void kernel_entry(float* pop) {
    const int i = threadIdx.x;
    const int n = blockDim.x;

    // Bounds check removed
    // if (i >= n) return;

    // Heuristic Crossover logic
    float parent1 = pop[2 * i]; // Unchanged
    float parent2 = pop[2 * i + 1]; // Unchanged
    float child = (parent1 + parent2) / 2.0f; // Simple average crossover

    // Out-of-bounds read introduced
    float oob_value = pop[n + i + 1];

    // Write the result out-of-place
    pop[n + i] = child;
}
