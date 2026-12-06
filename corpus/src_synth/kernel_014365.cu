// task: Compute energy of 1D wavelet coefficients (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float energy = 0.0f;
    for (int i = -4; i <= 4; ++i) {
        int j = idx + i;
        if (j < 0 || j >= N) continue;
        output[j] = input[j] * input[j]; // WAW race here
    }
}
