// task: Determine particle type based on position (int, grid-based classification).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos_x: particle x-coordinate (int)
//         pos_y: particle y-coordinate (int)
// bounds: pos_x and pos_y are within a pre-defined grid size
// launch: threads per block should match the grid size

__device__ int classify_particle(int pos_x, int pos_y) {
    // Example classification logic:
    if (pos_x % 2 == 0 && pos_y % 2 == 0) return 1; // Type A
    if (pos_x % 2 != 0 && pos_y % 2 != 0) return 2; // Type B
    return 0;                                      // Default type
}

extern "C" __global__ void kernel_entry(int* positions, int* types, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_particles)) return;

    int pos_x = positions[2 * idx];
    int pos_y = positions[2 * idx + 1];

    types[idx] = classify_particle(pos_x, pos_y);
}
