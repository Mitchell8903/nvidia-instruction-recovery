// task: Resolve vehicle overlaps on a single lane (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vehicles: pointer to an array of floats representing vehicle positions
// bounds: vehicles array size is at least num_vehicles
// launch: grid-stride loop, num_blocks * blockDim.x = num_vehicles

extern "C" __global__ void kernel_entry(float* vehicles, int num_vehicles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    // Initialize shared memory
    extern __shared__ float shared_vehicles[];
    shared_vehicles[threadIdx.x] = vehicles[idx];
    __syncthreads();

    // Bounds check for shared memory access
    int shared_idx = threadIdx.x + 1;
    if (shared_idx < blockDim.x) {
        float dist = fabsf(shared_vehicles[0] - shared_vehicles[shared_idx]);  // Vulnerability: shared_idx is out of bounds
        if (dist < 1.0f) {
            // Handle overlap (e.g., reduce position)
            vehicles[idx] -= dist * 0.5f;
        }
    }

    __syncthreads();
}
