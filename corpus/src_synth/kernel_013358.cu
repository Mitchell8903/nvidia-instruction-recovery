// task: Apply a color map to a 1D array of scalar values (float to float4)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input array of floats, output array of float4s, size of the array
// bounds: size must be positive
// launch: grid-stride loop, each thread processes one element

extern "C" __global__ void kernel_entry(float* input, float4* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float value = input[idx];
    float4 color;

    // Example color map: linear interpolation between red and blue
    if (value < 0.5f) {
        color.x = 1.0f - 2.0f * value; // R
        color.y = 2.0f * value;         // G
        color.z = 0.0f;                 // B
        color.w = 1.0f;                 // A
    } else {
        color.x = 0.0f;                 // R
        color.y = 2.0f - 2.0f * value;  // G
        color.z = 2.0f * value;         // B
        color.w = 1.0f;                 // A
    }

    output[idx + 1] = color; // Out-of-bounds write here
}
