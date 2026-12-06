// task: 1D Stationary Wavelet Transform (SWT) level 2 decomposition (Haar, float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float haar_transform(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float haar_inverse_transform(float x, float y) {
    return (2.0f * x - y);
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output,
    int N
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N / 4) {
        const int i = idx << 1;
        const float a = input[i];
        const float b = input[i + 1];
        
        const float c = haar_transform(a, b);
        const float d = a - b;

        output[i] = c;
        output[i + N / 4] = d;
    }
}
