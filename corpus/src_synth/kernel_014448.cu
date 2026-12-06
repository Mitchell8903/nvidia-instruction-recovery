// task: Scale 2D wavelet coefficients adaptively based on energy (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input 2D wavelet coefficients
//         output: float* - Output 2D wavelet coefficients
//         energy: float* - Energy values for each coefficient
//         rows: int - Number of rows in the wavelet coefficients matrix
//         cols: int - Number of columns in the wavelet coefficients matrix
// bounds: input and output must be accessible from all threads. Energy array is precomputed.
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

__device__ float adaptScale(float coeff, float energy) {
    return coeff * (energy > 0 ? sqrtf(1 / energy) : 1.0f);
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    float* energy,
    int rows,
    int cols
) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        // Removed __syncthreads() here to introduce WAR race
        output[row * cols + col] = adaptScale(input[row * cols + col], energy[row * cols + col]);
    }
}
