// task: Batch convert N 3x3 rotation matrices to rotation vectors (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   R - input array of N 3x3 rotation matrices (float*), n - number of matrices (int)
// bounds: none
// launch: grid-stride loop, block size multiple of 8 in x dimension

extern "C" __global__ void kernel_entry(float* R, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float* r = R + idx * 9;
    float theta = acosf(0.5f * (r[0] + r[4] + r[8] - 1.0f));
    __syncthreads(); // Removed syncthreads here
    float sin_theta_over_2 = 1.0f / sqrtf(3.0f) * sinf(theta);

    if (sin_theta_over_2 == 0.0f) {
        // Handle the case where theta is close to 0
        r[0] = 0.0f;
        r[1] = 0.0f;
        r[2] = 0.0f;
    } else {
        r[0] = sin_theta_over_2 * (r[5] - r[7]);
        r[1] = sin_theta_over_2 * (r[6] - r[2]);
        r[2] = sin_theta_over_2 * (r[1] - r[3]);
    }
}
