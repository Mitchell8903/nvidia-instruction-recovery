// task: Calculate the perceived time gap by drivers (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculatePerceivedTimeGap(float driver1, float driver2) {
    return fabsf(driver1 - driver2);
}

extern "C" __global__ void kernel_entry(float* output, const float* drivers1, const float* drivers2, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        // Inject WAW data race by removing atomicity
        output[idx] = calculatePerceivedTimeGap(drivers1[idx], drivers2[idx]);  // Removed atomic operation
    }
}
