// task: Calculate the average number of stops per trip (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   stopsPerTrip[] - array of integers representing stops per trip
// bounds: stopsPerTrip is not empty, numTrips > 0
// launch: gridDim.x * blockDim.x >= numTrips

extern "C" __global__ void kernel_entry(int* stopsPerTrip, int numTrips, float* averageStops) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= numTrips) {  // One out-of-bounds read introduced here
        atomicAdd(averageStops, static_cast<float>(stopsPerTrip[idx]));
    }
}
