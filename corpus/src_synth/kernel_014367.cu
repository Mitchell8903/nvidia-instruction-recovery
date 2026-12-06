// task: Compute energy of 3D wavelet coefficients (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float pointer to 3D wavelet coefficients, output: float pointer to store energy values, sizeX: int width of the data, sizeY: int height of the data, sizeZ: int depth of the data
// bounds: input and output pointers are valid for [0, sizeX*sizeY*sizeZ), sizeX > 0, sizeY > 0, sizeZ > 0
// launch: grid stride loop, each thread computes energy for a single coefficient

extern "C" __global__ void kernel_entry(float *input, float *output, int sizeX, int sizeY, int sizeZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long linearIdx = idx / (sizeY * sizeZ);
    long long row = (idx / sizeZ) % sizeY;
    long long col = idx % sizeX;

    if (linearIdx < sizeX && row < sizeY && col < sizeZ) {
        float energy = input[idx] * input[idx];
        output[idx] = energy;
    }
}
