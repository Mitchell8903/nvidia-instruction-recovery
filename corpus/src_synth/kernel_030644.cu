// task: FDTD 2D pressure update writing to surface memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inPressure: float* - input pressure field
//         outSurface: float* - output surface pressure
// bounds: inPressure is a 2D array of size width x height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(float* inPressure, float* outSurface, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    // Perform pressure update logic here
    float newPressure = inPressure[y * width + x] * 0.9f; // Example operation

    outSurface[y * width + x] = newPressure; // OOB write: shifted index by +1
}
