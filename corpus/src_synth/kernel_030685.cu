// task: FEM 3D element stress calculation from displacement (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   displacements: pointer to float displacement array
// bounds: gridDim.x * blockDim.x = total number of nodes in a 3D mesh
// launch: gridDim.x * blockDim.x must match the number of nodes

extern "C" __global__ void kernel_entry(float* displacements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Example operation: calculate stress from displacement
    float displacement = displacements[idx]; // Normal read
    float stress = displacement * 10.0f; // Simple linear transformation

    // Introduce out-of-bounds read by shifting the index +1
    float oob_value = displacements[idx + 1];

    // Store the result (not shown here, as it's not specified)
}
