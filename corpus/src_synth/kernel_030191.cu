// task: Prioritize 3D face flips based on the `insphere` value (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   insphere (input array of floats)
// bounds: gridDim.x * blockDim.x >= number of elements in insphere
// launch: 1D launch with one block per element

__device__ __forceinline__ float safe_div(float a, float b) {
    return b != 0.0f ? a / b : 0.0f;
}

extern "C" __global__ void kernel_entry(float* insphere) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    // Ensure bounds
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    float value = safe_div(1.0f, insphere[idx]);
    insphere[idx] = value; // WAW data race vulnerability introduced here
}
