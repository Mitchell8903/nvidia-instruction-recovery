// task: Compute 20 MFCCs from 40 Mel filter bank energies (float, DCT-II)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float dct2(float x[], int n) {
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += x[k] * cos(M_PI / n * (2 * threadIdx.x + 1) * k);
    }
    return sum * sqrt(2.0f / n);
}

extern "C" __global__ void kernel_entry(float mel_energies[40]) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 20) {
        float mfcc = dct2(mel_energies, 40);
        // Remove the synchronization barrier
        __shared__ float mfccs[20];
        mfccs[threadIdx.x] = mfcc;
    }
}
