// task: Apply spectral decomposition (CWT) to 3D volume, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputVolume - input 3D volume data in float format
//         outputVolume - output 3D volume data after spectral decomposition
//         kernelWidth - width of the wavelet kernel
//         gridDimX, gridDimY, gridDimZ - dimensions of the grid
// bounds: inputVolume and outputVolume are allocated with sufficient size to hold the results
// launch: gridDimX * blockDim.x = volume width, gridDimY * blockDim.y = volume height, gridDimZ * blockDim.z = volume depth

__device__ float waveletKernel(float x, int kernelWidth) {
    return exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* inputVolume, float* outputVolume, int kernelWidth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < gridDim.x && y < gridDim.y && z < gridDim.z) {
        float result = 0.0f;
        for (int k = -kernelWidth / 2; k <= kernelWidth / 2; ++k) {
            long long nx = x + k;
            if (nx >= 0 && nx < gridDim.x) {
                result += waveletKernel(x - nx, kernelWidth);
            }
        }
        // Removed __syncthreads() here to introduce WAR data race
        outputVolume[z * gridDim.y * gridDim.x + y * gridDim.x + x] = result;
    }
}
