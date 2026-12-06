// task: Simulate the impact of ride-sharing services on traffic patterns (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridDim.x = number of grid cells, blockDim.x = cells per block, sharedMemSize = bytes for shared memory
// bounds: gridDim.x * blockDim.x must not exceed the total number of unique grid cell indices
// launch: Grid-stride loop through all grid cells

extern "C" __global__ void kernel_entry(int* trafficData, int* rideShareData, int* resultData, int gridSize) {
    long long globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (globalIndex < gridSize) {
        // Initialize shared memory for each block
        extern __shared__ int sharedTraffic[];
        sharedTraffic[threadIdx.x] = trafficData[globalIndex];
        
        // Perform the impact calculation using shared data
        int rideShareImpact = 0;
        for (int i = 0; i < blockDim.x; ++i) {
            if (globalIndex + i < gridSize) {
                rideShareImpact += rideShareData[globalIndex + i];
            }
        }
        
        // Synchronize threads to ensure all data is written to shared memory
        __syncthreads();
        
        // Write the result back to global memory
        resultData[globalIndex] = sharedTraffic[threadIdx.x] - rideShareImpact;
    }
}
