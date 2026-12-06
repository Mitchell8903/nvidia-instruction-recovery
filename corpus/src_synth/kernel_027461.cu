// task: Perform 3D Inverse Haar Wavelet Transform on a cube (float, one level, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, size: dimension of the cube (must be a power of 2)
// bounds: size must be a power of 2
// launch: gridDim.x = blockDim.x = size / 2

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform the inverse Haar Wavelet Transform
    for (int s = 2; s <= size; s <<= 1) {
        int half_s = s / 2;
        int i = idx * s;
        float a = input[i];
        float b = input[i + half_s];
        output[i] = 0.5f * (a + b);
        output[i + half_s] = 0.5f * (b - a);
    }
}
