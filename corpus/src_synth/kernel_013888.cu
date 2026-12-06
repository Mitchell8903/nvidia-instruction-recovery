// task: Float 1D Haar Wavelet Transform (DWT)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float haar_transform(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float haar_inverse_transform(float c, float d) {
    return (c - d) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    // Perform Haar wavelet transform
    for (long long s = 1; s < N; s <<= 1) {
        if ((idx & (s - 1)) == 0) {
            float c = input[idx];
            float d = input[idx + s];
            output[idx + s] = haar_inverse_transform(c, d); // Removed __syncthreads()
            output[idx] = haar_transform(c, d);
        }
    }
}
