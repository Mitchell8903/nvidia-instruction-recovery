// task: Calculate solvent density profile around a solute (float, histogram).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   solutePos: float[3] - position of solute
// bounds: 0 <= x, y, z < gridDim.x, gridDim.y, gridDim.z
// launch: (gridDim.x, gridDim.y, gridDim.z) with block size (1, 1, 1)
extern "C" __global__ void kernel_entry(float* solutePos, int* densityProfile, float spacing, int numBins) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        return; // Only process the position components
    }

    const int binIdx = idx - 3; // Convert from 3 to 0-based index for density profile

    float soluteX = solutePos[0];
    float soluteY = solutePos[1];
    float soluteZ = solutePos[2];

    float x = blockIdx.x * spacing;
    float y = blockIdx.y * spacing;
    float z = blockIdx.z * spacing;

    int dx = __float2int_rz(abs(x - soluteX) / spacing);
    int dy = __float2int_rz(abs(y - soluteY) / spacing);
    int dz = __float2int_rz(abs(z - soluteZ) / spacing);

    if (dx < numBins && dy < numBins && dz < numBins) {
        atomicAdd(&densityProfile[binIdx * numBins + dx * numBins + dy * numBins + dz], 1);
    }
}
