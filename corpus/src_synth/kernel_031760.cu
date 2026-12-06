// task: Power system event classification (faults, outages, oscillations, int codes)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input data array of floats; n - number of elements in data
// bounds: n >= 1
// launch: grid-stride loop over data elements

__device__ float classify_event(float* data, int idx) {
    // Placeholder for event classification logic
    if (data[idx] < 0.0f) return -1.0f; // Fault
    if (data[idx] > 100.0f) return 1.0f; // Outage
    if (data[idx] > 50.0f && data[idx] < 60.0f) return 2.0f; // Oscillation
    return 3.0f; // Int code
}

extern "C" __global__ void kernel_entry(float* data, float* results, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float result = classify_event(data, idx);
    if (threadIdx.x == 0) { // Removed __syncthreads() here
        results[blockIdx.x] = result;
    }
}
