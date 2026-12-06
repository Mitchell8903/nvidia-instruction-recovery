// task: Reconstruct Z boson candidates from lepton pairs (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p1_x: float, x-coordinate of the first lepton's 4-momentum
//         p1_y: float, y-coordinate of the first lepton's 4-momentum
//         p1_z: float, z-coordinate of the first lepton's 4-momentum
//         p1_t: float, t-coordinate of the first lepton's 4-momentum
//         p2_x: float, x-coordinate of the second lepton's 4-momentum
//         p2_y: float, y-coordinate of the second lepton's 4-momentum
//         p2_z: float, z-coordinate of the second lepton's 4-momentum
//         p2_t: float, t-coordinate of the second lepton's 4-momentum
// bounds: grid.x * blockDim.x >= number_of_lepton_pairs
// launch: <number_of_lepton_pairs> / (grid.x * blockDim.x)
extern "C" __global__ void kernel_entry(float* p1_x, float* p1_y, float* p1_z, float* p1_t,
                                       float* p2_x, float* p2_y, float* p2_z, float* p2_t) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    //if (idx >= gridDim.x * blockDim.x) return;  // Removed bounds check

    // Example reconstruction: calculate invariant mass squared
    float dx = p1_x[idx] - p2_x[idx];
    float dy = p1_y[idx] - p2_y[idx];
    float dz = p1_z[idx] - p2_z[idx];
    float dt = p1_t[idx] - p2_t[idx];

    float invariant_mass_squared = dx * dx + dy * dy + dz * dz - dt * dt;

    // Store the result (invariant mass squared) somewhere, e.g., in a shared memory array or global memory
    p1_x[idx + 1] = invariant_mass_squared;  // Shifted write index by +1
}
