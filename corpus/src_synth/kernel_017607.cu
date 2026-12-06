// task: Compute N 3x3 rotation matrix exponential maps from skew-symmetric matrices (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n - number of 3x3 rotation matrices to compute, A - input skew-symmetric matrices (float), R - output rotation matrices (float)
// bounds: n > 0, A is a pointer to an array of n * 9 floats, R is a pointer to an array of n * 9 floats
// launch: gridDim.x * blockDim.x >= n, blockDim.x > 0

extern "C" __global__ void kernel_entry(int n, const float* A, float* R) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float* a = A + idx * 9;
    float* r = R + idx * 9;

    // Initialize the rotation matrix to identity
    r[0] = 1.0f; r[1] = 0.0f; r[2] = 0.0f;
    r[3] = 0.0f; r[4] = 1.0f; r[5] = 0.0f;
    r[6] = 0.0f; r[7] = 0.0f; r[8] = 1.0f;

    // Compute the rotation matrix exponential
    float a12 = a[3], a21 = -a[3];
    float a23 = a[6], a32 = -a[6];
    float a13 = a[7], a31 = -a[7];

    float a_norm = sqrt(a12 * a21 + a23 * a32 + a13 * a31);
    if (a_norm < 1e-5f) return;

    float theta = a_norm;
    float c = cos(theta), s = sin(theta);

    r[0] += c; r[1] -= s * a31; r[2] += s * a21;
    r[3] += s * a12; r[4] += c; r[5] -= s * a32;
    r[6] -= s * a13; r[7] += s * a23; r[8] += c;

    if (threadIdx.x < blockDim.x - 1) __syncthreads();
}
