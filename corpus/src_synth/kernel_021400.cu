// task: Apply float boundary handling after bat position update
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (float): current position, bounds (-1000 to 1000), launch (grid-stride loop)
// bounds: pos is within [-1000, 1000]
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* pos) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    __syncthreads();

    float current_pos = pos[idx];

    // Boundary handling
    if (current_pos < -1000.0f) {
        pos[idx] = -1000.0f;
    } else if (current_pos > 1000.0f) {
        pos[idx] = 1000.0f;
    }

    __syncthreads();

    // OOB write vulnerability
    pos[idx + 1] = current_pos;  // Shifted index by +1
}
