// task: Compute `float` absolute difference between two `double` arrays (converted to `float`).
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_a: pointer to first double array, d_b: pointer to second double array, n: number of elements
// bounds: d_a and d_b are valid for 0 <= i < n, where i is the thread index
// launch: 1D block grid with each thread processing one element

extern "C" __global__ void kernel_entry(double* d_a, double* d_b, float* d_diff, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float a = static_cast<float>(d_a[idx]);
        float b = static_cast<float>(d_b[idx]);
        d_diff[idx] = fabsf(a - b);
    }
}
