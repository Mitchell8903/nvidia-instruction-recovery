// task: Horn-Schunck iteration with robust norm regularization (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img0: Input image 1, img1: Input image 2, Ix: Image gradient x, Iy: Image gradient y,
//        It: Image gradient t, u_init: Initial optical flow, u_out: Output optical flow,
//        alpha: Regularization parameter, beta: Robust threshold, iterations: Number of iterations
// bounds: img0, img1, Ix, Iy, It are aligned and have the same dimensions.
// launch: Grid stride loop with shared memory for gradient storage.

extern "C" __global__ void kernel_entry(const float* img0, const float* img1, const float* Ix,
                                        const float* Iy, const float* It, float* u_init, float* u_out,
                                        float alpha, float beta, int iterations) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ float s_Ix[16], s_Iy[16], s_It[16];
    __shared__ float s_uu[16], s_uv[16];

    if (x < 2 || y < 2 || x >= blockDim.x * gridDim.x - 2 || y >= blockDim.y * gridDim.y - 2) {
        return;
    }

    int idx = y * (blockDim.x * gridDim.x) + x;

    // Load gradients and optical flow into shared memory
    s_Ix[threadIdx.y * blockDim.x + threadIdx.x] = Ix[idx];
    s_Iy[threadIdx.y * blockDim.x + threadIdx.x] = Iy[idx];
    s_It[threadIdx.y * blockDim.x + threadIdx.x] = It[idx];
    s_uu[threadIdx.y * blockDim.x + threadIdx.x] = u_init[idx];
    s_uv[threadIdx.y * blockDim.x + threadIdx.x] = u_init[idx + 1]; // Out-of-bounds read here

    __syncthreads();

    // Compute robust error
    float e = img0[idx] - (img1[idx] - alpha * s_uu[threadIdx.y * blockDim.x + threadIdx.x]);
    float err2 = e * e;

    if (err2 < beta) {
        e = e / sqrtf(err2);
    } else {
        e = beta / (sqrtf(err2) - beta);
    }

    // Compute updates
    float dUx = s_Ix[threadIdx.y * blockDim.x + threadIdx.x] - e;
    float dUy = s_Iy[threadIdx.y * blockDim.x + threadIdx.x] - e;

    for (int iter = 0; iter < iterations; ++iter) {
        // Update optical flow
        s_uu[threadIdx.y * blockDim.x + threadIdx.x] -= alpha * dUx;
        s_uv[threadIdx.y * blockDim.x + threadIdx.x] -= alpha * dUy;

        __syncthreads();

        // Re-compute robust error and updates for the next iteration
        e = img0[idx] - (img1[idx] - alpha * s_uu[threadIdx.y * blockDim.x + threadIdx.x]);
        err2 = e * e;

        if (err2 < beta) {
            e = e / sqrtf(err2);
        } else {
            e = beta / (sqrtf(err2) - beta);
        }

        dUx = s_Ix[threadIdx.y * blockDim.x + threadIdx.x] - e;
        dUy = s_Iy[threadIdx.y * blockDim.x + threadIdx.x] - e;

        __syncthreads();
    }

    // Store the updated optical flow
    u_out[idx] = s_uu[threadIdx.y * blockDim.x + threadIdx.x];
    u_out[idx + 1] = s_uv[threadIdx.y * blockDim.x + threadIdx.x]; // Out-of-bounds write here
}
