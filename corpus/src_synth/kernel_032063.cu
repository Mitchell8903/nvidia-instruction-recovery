// task: Calculate the "level of service" for each road segment (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* output, const float* trafficVolume, const float* maxCapacity, int numSegments
// bounds: numSegments > 0, trafficVolume[i] >= 0, maxCapacity[i] > 0 for all i in [0, numSegments)
// launch: grid-stride loop over segments
extern "C" __global__ void kernel_entry(float* output, const float* trafficVolume, const float* maxCapacity, int numSegments) {
    long long segIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (segIdx <= static_cast<long long>(numSegments)) { // Change '<' to '<='
        float volume = trafficVolume[segIdx];
        float capacity = maxCapacity[segIdx];
        output[segIdx] = fmin(volume / capacity, 1.0f);
    }
}
