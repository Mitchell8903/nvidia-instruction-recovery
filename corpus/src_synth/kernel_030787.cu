// task: FDTD 2D update with a Gaussian pulse source (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gridWidth (int): Width of the grid
// bounds: gridWidth > 0
// launch: <<<gridWidth, 1>>>
extern "C" __global__ void kernel_entry(int* field, int* source, int gridWidth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridWidth) return;

    // Gaussian pulse center and standard deviation
    const float centerX = gridWidth / 2.0f;
    const float sigma = gridWidth / 10.0f;

    // Calculate the distance from the center of the source
    float distance = idx - centerX;

    // Gaussian function: A * exp(-(x^2) / (2 * sigma^2))
    float pulseValue = exp(-(distance * distance) / (2.0f * sigma * sigma));

    // Update field with source value
    field[idx] += source[idx + 1] * pulseValue;  // Out-of-bounds READ here
}
