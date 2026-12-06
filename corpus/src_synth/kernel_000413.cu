// task: Vector median (find median of elements) float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_median(float *data, int n) {
    if (n == 0) return 0.0f;
    if (n % 2 == 1) return data[n / 2];
    return (data[(n - 1) / 2] + data[n / 2]) / 2.0f;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = calculate_median(input + idx * n, n);
    }
}
