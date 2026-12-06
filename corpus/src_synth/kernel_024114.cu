// task: Halley's method for float, with a check for the third derivative
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0 - initial guess for the root
//        f  - function to find the root of
//        df - first derivative of the function
//        ddf - second derivative of the function
//        dddf - third derivative of the function
// bounds: x0 should be within the domain of f, df, ddf, and dddf
// launch: grid-stride loop with linear index for x0

__device__ float halley(float x0, float f, float df, float ddf, float dddf) {
    if (fabs(dddf) < 1e-6f) return x0; // Avoid division by zero in third derivative check
    float delta = -2 * f * df / (2 * df * df - f * dddf);
    return x0 + delta;
}

extern "C" __global__ void kernel_entry(float* out, const float* x0, const float* f, const float* df, const float* ddf, const float* dddf, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    __shared__ float shared_x[256];
    shared_x[threadIdx.x] = x0[i];
    __syncthreads();

    float result = halley(shared_x[threadIdx.x], f[i], df[i], ddf[i], dddf[i]);
    out[i] = result;
}

extern "C" __global__ void kernel_entry_vuln(float* out, const float* x0, const float* f, const float* df, const float* ddf, const float* dddf, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    __shared__ float shared_x[256];
    shared_x[threadIdx.x] = x0[i];
    __syncthreads();

    float result = halley(shared_x[threadIdx.x], f[i], df[i], ddf[i], dddf[i+1]); // Out-of-bounds read
    out[i] = result;
}
