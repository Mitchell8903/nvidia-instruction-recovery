// task: Update `float` electron density using photoionization rates and recombination.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* electronDensity, const float* photoionizationRates, const float* recombinationRates, int gridWidth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridWidth * gridWidth * gridWidth) {
        return;
    }
    
    __shared__ float sharedElectronDensity[27];
    
    // Load data into shared memory
    int x = idx % gridWidth;
    int y = (idx / gridWidth) % gridWidth;
    int z = idx / (gridWidth * gridWidth);
    long long linearIdx = z * gridWidth * gridWidth + y * gridWidth + x;
    
    if (x < 2 && y < 2 && z < 2) {
        sharedElectronDensity[x] = electronDensity[linearIdx];
    }
    
    // Remove the synchronization barrier
    // __syncthreads();
    
    // Apply photoionization and recombination rates
    float newDensity = sharedElectronDensity[x] * (1.0f - photoionizationRates[linearIdx]) * (1.0f + recombinationRates[linearIdx]);
    
    electronDensity[linearIdx] = newDensity;
}
