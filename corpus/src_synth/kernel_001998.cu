// task: Compute 1D C2R double IFFT (radix-2)
// injection_type: war_data_race

#include <cuda_runtime.h>
#define PI 3.14159265358979323846

__device__ double cexp(double x) {
    return exp(x);
}

__device__ void ifft_c2r(double *a, int n) {
    for (int s = n / 2; s > 0; s /= 2) {
        for (long long k = 0; k < s; k++) {
            long long i1 = 2 * k * s;
            long long i2 = i1 + s;
            double t = cexp(-2.0 * PI * k / n);
            double a_i1_re = a[i1];
            double a_i1_im = a[i1 + 1];
            double a_i2_re = a[i2];
            double a_i2_im = a[i2 + 1];

            // Removed __syncthreads() here
            a[i1] = a_i1_re + t * a_i2_re;
            a[i1 + 1] = a_i1_im + t * a_i2_im;
            a[i2] = a_i1_re - t * a_i2_re;
            a[i2 + 1] = a_i1_im - t * a_i2_im;
        }
    }
}

extern "C" __global__ void kernel_entry(double *a, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        ifft_c2r(a + 2 * idx, n);
    }
}
