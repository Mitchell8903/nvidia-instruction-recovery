// task: General: Compute Pearson correlation coefficient between two float feature vectors
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: pointer to first vector, y: pointer to second vector, n: number of elements in vectors
// bounds: n > 0
// launch: one block per element, one thread per block
extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float sum_x = 0.0f;
    float sum_y = 0.0f;
    float sum_xy = 0.0f;
    float sum_xx = 0.0f;
    float sum_yy = 0.0f;

    __shared__ float shared_sum_x[256];
    __shared__ float shared_sum_y[256];
    __shared__ float shared_sum_xy[257]; // Changed size to 257
    __shared__ float shared_sum_xx[256];
    __shared__ float shared_sum_yy[256];

    shared_sum_x[threadIdx.x] = x[idx];
    shared_sum_y[threadIdx.x] = y[idx];
    shared_sum_xy[threadIdx.x] = x[idx] * y[idx]; // Added out-of-bounds write here
    shared_sum_xx[threadIdx.x] = x[idx] * x[idx];
    shared_sum_yy[threadIdx.x] = y[idx] * y[idx];

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum_x[threadIdx.x] += shared_sum_x[threadIdx.x + s];
            shared_sum_y[threadIdx.x] += shared_sum_y[threadIdx.x + s];
            shared_sum_xy[threadIdx.x] += shared_sum_xy[threadIdx.x + s]; // Out-of-bounds read here
            shared_sum_xx[threadIdx.x] += shared_sum_xx[threadIdx.x + s];
            shared_sum_yy[threadIdx.x] += shared_sum_yy[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&sum_x, shared_sum_x[0]);
        atomicAdd(&sum_y, shared_sum_y[0]);
        atomicAdd(&sum_xy, shared_sum_xy[0]); // Out-of-bounds read here
        atomicAdd(&sum_xx, shared_sum_xx[0]);
        atomicAdd(&sum_yy, shared_sum_yy[0]);
    }

    __syncthreads();

    float mean_x = sum_x / n;
    float mean_y = sum_y / n;

    float numerator = sum_xy - n * mean_x * mean_y;
    float denominator = sqrt((sum_xx - n * mean_x * mean_x) * (sum_yy - n * mean_y * mean_y));

    if (denominator == 0.0f) {
        y[idx] = 0.0f; // undefined correlation coefficient
    } else {
        y[idx] = numerator / denominator;
    }
}
