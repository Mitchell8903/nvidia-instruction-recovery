// task: Apply `float` logarithmic interpolation for table lookup (`logf`, `expf`).
// injection_type: oob_read

// args:   float* input, float* output, int* indices, float factor, int N
// bounds: 0 <= indices[i] < N for all i
// launch: grid-stride loop

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* indices, float factor, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int lowerIndex = indices[idx];
    int upperIndex = lowerIndex + 1; // Remove this line to create an out-of-bounds read
    if (upperIndex >= N) return;

    float lowerValue = input[lowerIndex];
    float upperValue = input[upperIndex]; // This will now read past the end of the array

    float interpolatedValue = lowerValue + factor * (upperValue - lowerValue);
    output[idx] = expf(logf(interpolatedValue));
}
