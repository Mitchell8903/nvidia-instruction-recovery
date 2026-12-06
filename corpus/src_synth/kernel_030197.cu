// task: Process a small localized batch of faces for legalization using warp shuffle (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* faces - input face data
// bounds: faces is at least 16 elements
// launch: gridDim.x * blockDim.x must be a multiple of 16

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(float* faces) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 8) { // Modified line to introduce barrier divergence
        // Example operation: clamp each face value to the range [0.0, 1.0]
        faces[idx] = clamp(faces[idx], 0.0f, 1.0f);
    }
}
