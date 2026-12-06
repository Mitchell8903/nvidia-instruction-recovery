// task: Graph isomorphism: vertex invariant calculation (int invariant)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph1, int* graph2, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int invariant1 = graph1[idx];
    // Removed syncthreads here to introduce WAR
    const int invariant2 = graph2[idx];

    if (invariant1 != invariant2) {
        // Handle mismatch (e.g., mark as non-isomorphic)
        // This is a placeholder; actual handling depends on the application
    }
}
