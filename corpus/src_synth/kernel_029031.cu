// task: Normalize point intensity values (float, map to [0, 1])
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *input: input array of intensity values
// bounds: input is a non-empty array with at least one element
// launch: any positive grid/block size

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(float *input, int numElements) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= static_cast<long long>(numElements)) {
        return;
    }

    float value = input[globalIdx];
    value = clamp(value, 0.0f, 255.0f); // Assuming intensity values are in [0, 255]
    value = value / 255.0f;            // Normalize to [0, 1]

    input[globalIdx + 1] = value; // Out-of-bounds write
}
