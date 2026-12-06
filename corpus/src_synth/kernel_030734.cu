// task: FIR filter application to audio stream (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float fir_filter(float sample, float *coeffs, int coeff_count, float *state) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float shared_state[1024];

    if (idx < coeff_count) {
        shared_state[threadIdx.x] = state[idx];
    } else {
        shared_state[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float result = 0.0f;
    for (int i = 0; i <= coeff_count; ++i) { // Out-of-bounds write here
        result += coeffs[i] * shared_state[(threadIdx.x + i) % coeff_count];
    }

    return result;
}

extern "C" __global__ void kernel_entry(float *input, float *output, float *coeffs, int coeff_count, float *state, int sample_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count) {
        return;
    }

    output[idx] = fir_filter(input[idx], coeffs, coeff_count, state);
}
