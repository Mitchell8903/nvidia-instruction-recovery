// task: Compute total electrostatic energy from PME reciprocal space (complex float)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#define PI 3.141592653589793f

__device__ inline float complex_mul_re(float a, float b, float c, float d) {
    return a * c - b * d;
}

__device__ inline float complex_mul_im(float a, float b, float c, float d) {
    return a * d + b * c;
}

extern "C" __global__ void kernel_entry(const float* pme_recip, int n_grid_points, float* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_grid_points) return;

    float re_sum = 0.0f, im_sum = 0.0f;
    for (long long j = 0; j < n_grid_points; ++j) {
        const float re = pme_recip[j * 2];
        const float im = pme_recip[j * 2 + 1];
        const float re2 = complex_mul_re(re, im, re, im);
        const float im2 = complex_mul_im(re, im, re, im);
        re_sum += re2;
        im_sum += im2;
    }

    result[0] = re_sum * PI / n_grid_points;  // Removed __syncthreads() here
}
