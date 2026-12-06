// task: Update ant tour array after a successful local search (int).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* tour, int n, int new_cost, int best_index) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bounds check
    if (best_index < 0 || best_index >= n) return;

    // Update ant tour array
    if (idx == best_index) {
        tour[idx] = new_cost;  // OOB write: out of bounds index
    }
}
