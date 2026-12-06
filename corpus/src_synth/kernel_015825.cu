// task: Update `float` soil heat capacity from moisture content.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   soilHeatCapacityOut: output array for updated soil heat capacity
//         soilHeatCapacityIn: input array of initial soil heat capacities
//         moistureContent: array of moisture contents corresponding to each soil sample
//         numSamples: number of samples in the arrays (bounds: > 0)
// launch: grid-stride loop, one thread per sample

__device__ float updateSoilHeatCapacity(float soilHeatCapacityIn, float moistureContent) {
    // Example update rule: linear decrease as moisture increases
    return soilHeatCapacityIn * (1.0f - moistureContent);
}

extern "C" __global__ void kernel_entry(float* soilHeatCapacityOut, const float* soilHeatCapacityIn, const float* moistureContent, int numSamples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numSamples) {
        __syncthreads(); // Remove this barrier
        soilHeatCapacityOut[idx] = updateSoilHeatCapacity(soilHeatCapacityIn[idx], moistureContent[idx]);
    }
}
