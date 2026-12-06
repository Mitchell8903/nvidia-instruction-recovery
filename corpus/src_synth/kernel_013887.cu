// task: Float 1D Inverse Discrete Sine Transform (IDST)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input array of floats, output array of floats, length of arrays
// bounds: len > 0 and is power of two
// launch: grid size of 1 block per element, block size of len threads

__device__ float idst_coeff(int k, int N) {
    if (k == 0)
        return 1.0 / N;
    else
        return -sin(k * M_PI / (2 * N)) / (N * sin(k * M_PI / (2 * N)));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int len) {
    long long idx = blockIdx.x + threadIdx.x;

    if (idx < len) {
        float sum = 0.0;
        for (int k = 0; k < len; ++k) {
            sum += idst_coeff(k, len) * input[k];
        }
        output[idx] = sum; // Remove __syncthreads() here
    }
}
