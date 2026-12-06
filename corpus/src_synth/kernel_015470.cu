// task: Evaluate longwave radiation emission from `float` cloud layers.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* cloudLayers - pointer to the cloud layer data
// bounds: cloudLayers is assumed to be a 1D array of floats with dimensions (nClouds)
// launch: any positive grid/block size

__device__ float radiation_emission(float cloudLayer) {
    // Example emission calculation, replace with actual formula
    return expf(-cloudLayer * 0.5f);
}

extern "C" __global__ void kernel_entry(float* cloudLayers, float* emissions, int nClouds) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= nClouds) {
        return;
    }

    emissions[idx] = radiation_emission(cloudLayers[idx]); // Removed __syncthreads()
}
