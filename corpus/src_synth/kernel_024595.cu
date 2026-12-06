// task: Compute sum of squares total (SST) for R-squared calculation (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   y_pred - predicted values (double*)
//         y_true - true values (double*)
//         n      - number of elements (int)
// bounds: n > 0, valid pointers for y_pred and y_true
// launch: grid-stride loop with uniform block size

extern "C" __global__ void kernel_entry(double* y_pred, double* y_true, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double shared_data[256];
    double sum_of_squares = 0.0;

    for (; idx < n; idx += gridDim.x * blockDim.x) {
        double diff = y_pred[idx] - y_true[idx];
        sum_of_squares += diff * diff;
    }

    // Removed the __syncthreads() here to introduce a WAR data race
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (threadIdx.x < s) {
    //         shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
    //     }
    //     __syncthreads();
    // }

    if (threadIdx.x == 0) {
        atomicAdd(y_pred, sum_of_squares);
    }
}
