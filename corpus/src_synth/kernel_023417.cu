// task: Simpson's 1/3 Rule for double user-defined function (UDF) (f(x)) with shared memory reduction with vector loads
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   y_ptr: output array where results will be stored
//         f_ptr: input array representing function evaluations at points x
//         n:     number of intervals (must be a multiple of 2)
// bounds: y_ptr must have space for n/2 elements; f_ptr must have space for (n+1) elements
// launch: grid size: 1, block size: n/2
extern "C" __global__ void kernel_entry(float* y_ptr, const float* f_ptr, int n) {
    int i = threadIdx.x;
    if (i >= n / 2) return;

    __shared__ float s[32];
    float sum = 0.0f;

    // Load data into shared memory
    s[i] = (i == 0) ? f_ptr[0] : 4.0f * f_ptr[2 * i + 1];  // Out-of-bounds read here: f_ptr[2 * i + 1]
    if (i < n / 4) {
        s[i] += f_ptr[2 * i + 2];
    }
    __syncthreads();

    // Reduce sum using a grid-stride loop
    for (int stride = n / 32; stride > 0; stride /= 2) {
        if (i < stride) {
            s[i] += s[i + stride];
        }
        __syncthreads();
    }

    // Store the result in global memory
    if (i == 0) {
        y_ptr[blockIdx.x] = (f_ptr[1] + f_ptr[n - 1]) / 3.0f + s[0];
    }
}
