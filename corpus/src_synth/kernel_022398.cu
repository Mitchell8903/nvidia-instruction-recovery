// task: Calculate selection probabilities for an ant's unvisited neighbors (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *selection_probs - output array to store selection probabilities
// bounds: 0 <= index < num_neighbors, num_neighbors > 0
// launch: num_neighbors per thread

extern "C" __global__ void kernel_entry(float *selection_probs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize selection probability to 0.0f with out-of-bounds write vulnerability
    selection_probs[idx + 1] = 0.0f; // Shifted index by +1
}
