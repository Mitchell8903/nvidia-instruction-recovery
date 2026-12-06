// task: Two point crossover on half chromosomes, performing calculation in-place.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p1 - input/output parent chromosome 1
//         p2 - input/output parent chromosome 2
//         n  - number of genes in each chromosome
// bounds: n must be a multiple of 2 and within the range [0, SHRT_MAX]
// launch: grid-stride loop with block size of (32, 1)
extern "C" __global__ void kernel_entry(char* p1, char* p2, short n) {
    // Calculate global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds
    if (idx < n / 2) {
        // Perform crossover at midpoint
        char temp = p1[idx];
        // WAW data race injection: replace atomicAdd with non-atomic write
        p1[idx] = p2[n - idx - 1];
        // Remove if condition to unconditionally write different values to the same address
        p2[n - idx - 1] = temp;
    }
}
