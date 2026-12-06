// task: Batched 20 MFCC computation from 80 Mel energies (half, using pre-computed DCT matrix)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mfcc_out - output buffer for MFCC coefficients [out]
//         mel_energies - input buffer for Mel energies [in]
//         dct_matrix - pre-computed DCT matrix [in]
// bounds: mfcc_out and mel_energies are 2D arrays of dimensions (batch_size, 13)
//         dct_matrix is a 2D array of dimensions (13, 20)
// launch: gridDim.x = batch_size / blockDim.x
//         blockDim.x = any positive integer

__device__ float dot_product(float* a, float* b, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* mfcc_out, const float* mel_energies, const float* dct_matrix) {
    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= gridDim.x * blockDim.x) return;

    for (int i = 0; i < 20; ++i) {
        if (threadIdx.x < 10) { __syncthreads(); } // Introduce barrier divergence
        mfcc_out[batch_idx * 20 + i] = dot_product((float*)&mel_energies[batch_idx * 80], (float*)&dct_matrix[i * 80], 80);
    }
}
