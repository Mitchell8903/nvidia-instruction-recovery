// task: Batch-wise calculation of R-squared for double.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y_true: ground truth values, y_pred: predicted values, r_squared: output array for R-squared values, n_samples: number of samples in the batch
// bounds: n_samples is a positive integer and arrays are at least n_samples long
// launch: grid size: (1), block size: (n_samples)

extern "C" __global__ void kernel_entry(const double* y_true, const double* y_pred, double* r_squared, int n_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_samples) return;

    double true_val = y_true[idx];
    double pred_val = y_pred[idx];

    // Calculate the sum of squares for both true and predicted values
    double ss_total = 0.0;
    double ss_residual = 0.0;
    __shared__ double shared_y_true[256], shared_y_pred[256];
    shared_y_true[threadIdx.x] = true_val;
    shared_y_pred[threadIdx.x] = pred_val;
    __syncthreads();

    for (int i = 0; i < blockDim.x; ++i) {
        ss_total += shared_y_true[i] * shared_y_true[i];
        ss_residual += (shared_y_true[i] - shared_y_pred[i]) * (shared_y_true[i] - shared_y_pred[i]);
    }
    __syncthreads();

    // Reduce the sums across threads
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            ss_total += __shfl_sync(0xFFFFFFFF, shared_y_true[threadIdx.x + stride], threadIdx.x);
            ss_residual += __shfl_sync(0xFFFFFFFF, shared_y_true[threadIdx.x + stride] - shared_y_pred[threadIdx.x + stride], threadIdx.x);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        r_squared[idx + 1] = 1.0 - ss_residual / ss_total;  // Out-of-bounds write
    }
}
