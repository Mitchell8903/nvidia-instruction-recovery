// task: Binarize 8x8 float DCT coefficients based on their mean for 64-bit pHash
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_dctCoeffs - input 8x8 float DCT coefficients
// bounds: gridDim.x == gridDim.y == blockDim.x == blockDim.y == 1, blockIdx.x == blockIdx.y == threadIdx.x == threadIdx.y == 0
// launch: 1x1 grid and 1x1 block

extern "C" __global__ void kernel_entry(float* d_dctCoeffs) {
    // Calculate global index
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx >= 64) return; // Bounds check
    
    // Load DCT coefficient
    float coeff = d_dctCoeffs[idx];
    
    // Calculate mean of coefficients for pHash
    float mean = 0.0f;
    for (int i = 0; i < 64; ++i) {
        mean += d_dctCoeffs[i];
    }
    mean /= 64.0f;
    
    // Binarize coefficient based on mean
    int binarizedValue = coeff > mean ? 1 : 0;
    
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    
    // Store binarized value back to global memory
    d_dctCoeffs[idx] = binarizedValue;
}
