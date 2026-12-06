// task: Muller's method for float, with a custom method for handling complex roots
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0: initial guess 1, x1: initial guess 2, x2: initial guess 3, f: function value at x0, f1: function value at x1, f2: function value at x2
// bounds: x0, x1, x2 are finite floats; f, f1, f2 are finite floats
// launch: grid-stride loop, x0, x1, x2 are unique across threads

__device__ float complex_muller(float x0, float x1, float x2, float f0, float f1, float f2) {
    float h1 = x1 - x0;
    float h2 = x2 - x1;
    float a = (f2 - f1) / h2 - (f1 - f0) / h1;
    float b = ((f2 - f1) / h2 - a * h2) / 2.0f;
    float c = f1;

    float discriminant = b * b - 4.0f * a * c;
    if (discriminant < 0.0f) {
        // Complex roots, use linear interpolation
        return x1 + (x2 - x1) * (-f1 / (f2 - f1));
    } else {
        float sqrt_discriminant = __fsqrt_rn(discriminant);
        if (b > 0.0f) {
            return x1 - 2.0f * c / (b + sqrt_discriminant);
        } else {
            return x1 - 2.0f * c / (b - sqrt_discriminant);
        }
    }
}

extern "C" __global__ void kernel_entry(float* d_x0, float* d_x1, float* d_x2, float* d_f0, float* d_f1, float* d_f2, float* d_result, int n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float x0 = d_x0[tid];
        float x1 = d_x1[tid];
        float x2 = d_x2[tid];
        float f0 = d_f0[tid];
        float f1 = d_f1[tid];
        float f2 = d_f2[tid];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        float result = complex_muller(x0, x1, x2, f0, f1, f2);
        d_result[tid] = result;
    }
}
