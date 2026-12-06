// task: Compute temperature change due to viscous dissipation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_tempChange: output array for temperature changes
//         d_vel:        input array for velocities
//         d_diffCoeff:  diffusion coefficient
// bounds: linear arrays, grid-stride loop
// launch: dim3(1, 1), (gridDim.x * blockDim.x) == number of elements in d_tempChange

extern "C" __global__ void kernel_entry(float* d_tempChange, const float* d_vel, float d_diffCoeff) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds guard to introduce out-of-bounds read
    if (idx <= gridDim.x * blockDim.x) {
        float vel = d_vel[idx];  // This line introduces the out-of-bounds read vulnerability
        float tempChange = -d_diffCoeff * vel * vel;

        d_tempChange[idx] = tempChange;
    }
}
