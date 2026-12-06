// task: Float 1D Discrete Cosine Transform (DCT-II)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: Input float array to be transformed, length N.
// bounds: N is a power of two and greater than zero.
// launch: 1D block of size 32, 1D grid size N/32

__device__ __forceinline__ float dct2_weight(int k, int n) {
    if (k == 0) return sqrtf(1.0f / n);
    else return sqrtf(2.0f / n);
}

extern "C" __global__ void kernel_entry(float* input_data) {
    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float result = 0.0f;
    for (int k = 0; k < N; ++k) {
        float weight = dct2_weight(k, N);
        float x = input_data[k];
        result += weight * cosf(M_PI * idx * (2 * k + 1) / (2 * N)) * x;
    }
    // Remove the if guard that serializes writes
    input_data[idx] = result; // Vulnerable: Write-after-write data race
}
