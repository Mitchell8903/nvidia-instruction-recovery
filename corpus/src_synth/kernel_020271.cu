// task: Perform a Monte Carlo temperature annealing step (float, adjust kT)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* d_out, float* d_in, float kT, float alpha, int N
// bounds: 0 <= i < N for all indices i
// launch: grid-stride loop, N threads per block

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(float* d_out, float* d_in, float kT, float alpha, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float x = d_in[i];
    float new_x = x + alpha * (2.0f * __sinf(8.0f * kT * x) - 1.0f);
    float prob = sigmoid((x - new_x) / kT);
    if (__sinf(8.0f * kT * new_x) > 0.5f && prob >= __sinf(8.0f * kT * x)) {
        d_out[i] = new_x;
    } else {
        d_out[i] = x;
    }
}
