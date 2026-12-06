// task: Compute `float` sea ice growth/melt from thermodynamic model.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_seaIce: output array for sea ice thickness (float*), nCells: number of cells (int)
// bounds: nCells > 0, d_seaIce points to a valid float array of size at least nCells
// launch: nCells must be a multiple of the block size

__device__ float calculateSeaIceGrowth(float temperature, float salinity) {
    // Simulated growth/melt formula (simplified)
    return 0.1 * temperature + 0.2 * salinity;
}

extern "C" __global__ void kernel_entry(float* d_seaIce, int nCells, const float* d_temperature, const float* d_salinity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Remove bounds guard
    // if (idx >= static_cast<long long>(nCells)) return;

    float growth = calculateSeaIceGrowth(d_temperature[idx], d_salinity[idx]);
    d_seaIce[idx] += growth;  // Original index

    // Introduce out-of-bounds write
    d_seaIce[idx + 1] = growth;  // Shifted write by +1
}
