// task: Apply variable gain to mono audio (C[i] = A[i] * B[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input audio samples (float*), B - gain factors (float*), C - output audio samples (float*), N - number of samples (int)
// bounds: 0 <= i < N
// launch: grid-stride loop, linear memory access

__device__ float clip(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // WAW data race injection
    C[idx] = A[idx] * B[idx];  // Remove atomic/atomicCAS and remove the guard to introduce a race
}
