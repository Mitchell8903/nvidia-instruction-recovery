// task: PET scatter fraction calculation, float, from blank scans
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_out: output array to store scatter fractions
// bounds: gridDim.x * blockDim.x must be at least the number of voxels in the scan
// launch: 1D block and grid sizes, with total threads equal to or greater than the number of voxels

extern "C" __global__ void kernel_entry(float* d_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds
    if (idx >= static_cast<long long>(gridDim.x) * blockDim.x) {
        return;
    }

    // Perform scatter fraction calculation here
    // Example: d_out[idx] = ...; // replace with actual calculation

    // Removed __syncthreads() to introduce WAR data race
}
