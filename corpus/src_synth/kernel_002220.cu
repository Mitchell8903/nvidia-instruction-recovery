// task: Apply spectral centroid calculation to 1D float2 FFT output
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputFFT: input 1D FFT output, n: size of FFT
// bounds: n is a power of 2, valid index range for inputFFT is [0, n-1]
// launch: gridDim.x * blockDim.x should be at least n

extern "C" __global__ void kernel_entry(float2* inputFFT, float* outputCentroid, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float realSum = 0.0f;
    float imagSum = 0.0f;
    for (int i = 0; i < n; ++i) {
        realSum += inputFFT[i].x;
        imagSum += inputFFT[i].y;
    }

    // Removed __syncthreads() to introduce WAR data race

    float magnitudeSum = realSum * realSum + imagSum * imagSum;
    if (magnitudeSum == 0.0f) {
        outputCentroid[idx] = 0.0f;
    } else {
        outputCentroid[idx] = realSum / magnitudeSum * idx;
    }
}
