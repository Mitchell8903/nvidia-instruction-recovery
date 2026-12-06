// task: Update the atomic partitioning weights on a DFT grid based on current electron density, float.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dftGrid: pointer to DFT grid data (float), electronDensity: pointer to electron density data (float), weights: pointer to weights data (float)
// bounds: bounds of each dimension are known and fixed at compile time
// launch: grid stride loop, block size is 256

__device__ float computeWeight(float electronDensity) {
    return fmaxf(electronDensity, 0.0f);
}

extern "C" __global__ void kernel_entry(float* dftGrid, const float* electronDensity, float* weights, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long linearIdx = idx % (nx * ny * nz);
    
    if (linearIdx < nx * ny * nz) {
        float weight = computeWeight(electronDensity[linearIdx + 1]); // Out-of-bounds read
        weights[linearIdx] = weight;
    }
}
