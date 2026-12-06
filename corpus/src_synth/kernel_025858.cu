// task: Calculate correlation coefficient for two sets of random samples (floats).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, int n, float* result) {
    // args:   x - pointer to the first set of samples
    //         y - pointer to the second set of samples
    //         n - number of samples in each set
    //         result - pointer to store the correlation coefficient

    __shared__ float shared_x[256];
    __shared__ float shared_y[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        shared_x[tid] = x[i];
        shared_y[tid] = y[i];
    } else {
        shared_x[tid] = 0.0f;
        shared_y[tid] = 0.0f;
    }

    __syncthreads();

    float sum_x = 0.0f, sum_y = 0.0f, sum_xy = 0.0f, sum_xx = 0.0f, sum_yy = 0.0f;

    for (int i = tid; i < 256; ++i) {
        sum_x += shared_x[i]; // Out-of-bounds read
        sum_y += shared_y[i]; // Out-of-bounds read
        sum_xy += shared_x[i] * shared_y[i]; // Out-of-bounds read
        sum_xx += shared_x[i] * shared_x[i]; // Out-of-bounds read
        sum_yy += shared_y[i] * shared_y[i]; // Out-of-bounds read
    }

    __syncthreads();

    float mean_x = sum_x / n;
    float mean_y = sum_y / n;

    float numerator = n * sum_xy - sum_x * sum_y;
    float denominator = sqrtf(n * sum_xx - sum_x * sum_x) * sqrtf(n * sum_yy - sum_y * sum_y);

    if (denominator == 0.0f) {
        result[blockIdx.x] = 0.0f; // Avoid division by zero
    } else {
        result[blockIdx.x] = numerator / denominator;
    }
}
