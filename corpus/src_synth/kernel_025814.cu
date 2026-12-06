// task: Perform one step of Gibbs sampling for a 2D Bivariate Normal distribution (doubles).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mu_x, mu_y: means of the distribution; sigma_xx, sigma_xy, sigma_yy: covariance matrix elements; x_in: current sample in X; y_in: current sample in Y; x_out: output sample in X; y_out: output sample in Y
// bounds: x_out and y_out must be at least as large as grid size
// launch: (grid_size, block_size) where grid_size is the number of samples and block_size can be any value
extern "C" __global__ void kernel_entry(double mu_x, double mu_y, double sigma_xx, double sigma_xy, double sigma_yy, double* x_in, double* y_in, double* x_out, double* y_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ double shared_x[32];
    __shared__ double shared_y[32];

    double x_next, y_next;

    // Sample from the conditional distribution of X given Y
    shared_y[threadIdx.x] = y_in[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        shared_x[0] = mu_x + sigma_xx * (shared_y[1] - mu_y) / sigma_xy; // Out-of-bounds read: shared_y[1]
        x_next = shared_x[0];
    }
    __syncthreads();

    // Sample from the conditional distribution of Y given X
    shared_x[threadIdx.x] = x_out[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        shared_y[1] = mu_y + sigma_yy * (shared_x[1] - mu_x) / sigma_xy; // Out-of-bounds read: shared_x[1]
        y_next = shared_y[1];
    }
    __syncthreads();

    x_out[idx] = x_next;
    y_out[idx] = y_next;
}
