// task: Constant memory lookup for universal physical constants (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   C : constant memory array containing double precision constants
// bounds: C is a valid pointer to constant memory with at least N elements
// launch: 1 block of 1024 threads

__constant__ double C[1024];

extern "C" __global__ void kernel_entry() {
    int idx = threadIdx.x;
    if (idx < 1024) {
        // Example usage of constant memory
        double value = C[idx];
        // Perform some operation with the constant value
        C[idx] = value;  // Write-after-write data race
    }
}
