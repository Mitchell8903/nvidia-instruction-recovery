// task: Adaptive relay setting calculation (based on grid conditions, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *in_data: input data array
// bounds: in_data has at least 2 elements
// launch: grid stride loop

__device__ float adaptive_relay(float x, float threshold) {
    return (x > threshold) ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(float *in_data, float *out_data, int length, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < length - 1) {
        out_data[idx] = adaptive_relay(in_data[idx], threshold); // WAW race here
        out_data[idx] = adaptive_relay(in_data[idx + 1], threshold); // WAW race here
    }
}
