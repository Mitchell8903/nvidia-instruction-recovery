// task: SVD: Jacobi update for 2x2 submatrix (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= 2 || j >= 2) return;

    float a00 = A[0];
    float a01 = A[1];
    float a11 = A[3];

    // Jacobi update formula for a 2x2 submatrix
    float c = 0.5f * (a00 + a11);
    float s = 0.5f * (a00 - a11);

    if (s == 0) return;

    float r = sqrtf(s * s + a01 * a01);
    float t = s / r;
    float ct = cosf(t);
    float st = sinf(t);

    A[0] = ct * ct * a00 + 2.0f * ct * st * a01 - st * st * a11; // OOB write here
    A[1] = st * ct * a00 + (ct * ct - st * st) * a01 + st * ct * a11;
    A[3] = ct * st * a00 + st * ct * a01 + ct * ct * a11; // OOB write here
}
