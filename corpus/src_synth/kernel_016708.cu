// task: Calculate `float` event processing time based on `int` event type and `double` system load from `constant memory`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* eventType, double* load, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    int event = eventType[idx];
    double sysLoad = load[0]; // Only one load value for simplicity

    float processingTime = 0.0f;

    // Example processing time calculation based on event type and system load
    if (event < 16) {
        processingTime = 1.0f + sysLoad * 2.0f;
    } else {
        processingTime = 2.0f - sysLoad * 0.5f;
    }

    // Introduce raw data race by removing __syncthreads()
    output[idx] = processingTime; // Race condition here
}
