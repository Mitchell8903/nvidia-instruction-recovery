// task: Robust PnP with Tukey's biweight loss function (float, one iteration).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mat A (3x4), vec b (3x1), vec w (Nx1), float lambda
// bounds: N >= 1
// launch: (N + 255) / 256, 256

extern "C" __global__ void kernel_entry(float* A, float* b, float* w, float lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = b[0];

    if (idx >= N) return;

    float a11 = A[idx * 4];
    float a12 = A[idx * 4 + 1];
    float a13 = A[idx * 4 + 2];
    float a14 = A[idx * 4 + 3];
    float b_val = b[idx + 1];

    __syncthreads();

    float residual = b_val - (a11 * w[0] + a12 * w[1] + a13 * w[2]);
    float loss = residual * residual;
    if (loss > lambda) {
        loss = lambda * (sqrtf(loss / lambda) - 1);
    }
}
