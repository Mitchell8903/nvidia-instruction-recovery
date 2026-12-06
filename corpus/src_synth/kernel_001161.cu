// task: Layer Normalization, float32, over the last two dimensions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x (input tensor), gamma (scale factor), beta (shift factor), mean_out (output mean), var_out (output variance)
// bounds: x is a 3D tensor, gamma and beta are vectors of length C
// launch: grid size (1, 1, N) where N is the number of elements along the last dimension, block size (C, H, W)

extern "C" __global__ void kernel_entry(float* x, float* gamma, float* beta, float* mean_out, float* var_out, int C, int H, int W) {
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int w = blockIdx.z;

    __shared__ float shared_mean[1];
    __shared__ float shared_var[1];

    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        shared_mean[0] = 0.0f;
        shared_var[0] = 0.0f;
    }
    __syncthreads();

    long long idx = c * H * W + h * W + w;
    float xi = x[idx];
    float mi = xi - mean_out[c];

    atomicAdd(&shared_mean[0], mi);
    atomicAdd(&shared_var[0], mi * mi);

    // Removed the synchronization barrier here
    // __syncthreads();

    shared_mean[0] /= (H * W);
    shared_var[0] /= (H * W);
    shared_var[0] += 1e-5f;
    __syncthreads();

    float yi = (xi - shared_mean[0]) / sqrtf(shared_var[0]);
    x[idx] = gamma[c] * yi + beta[c];
}
