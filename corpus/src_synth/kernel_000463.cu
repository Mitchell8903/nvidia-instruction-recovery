// task: Vector dot product with Kahan summation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input vector 1, y - input vector 2, n - number of elements
// bounds: n > 0
// launch: grid-stride loop, one thread per element

__device__ float kahanSum(float *x, float *y, int i) {
    float sum = x[i] + y[i];
    float c = 0.0f;
    while (true) {
        float t = sum - c;
        if (fabs(t) >= fabs(x[i])) {
            c -= (t - sum);
            sum = t;
        } else {
            c -= (sum - t);
            sum = t;
        }
        break; // Kahan summation is done in one iteration for simplicity
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *x, float *y, float *result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        result[0] += kahanSum(x, y, idx);
    }
}
