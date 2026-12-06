// task: Apply binary thresholding (A[i]>T ? 1 : 0) to float image
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A[in] - input float image, T[shared] - threshold value
// bounds: A is a 2D array of size (W,H)
// launch: dim3 grid(W/H, H/W, 1); dim3 block(16, 16, 1)

__device__ __forceinline__ int apply_threshold(float val, float thresh) {
    return (val > thresh) ? 1 : 0;
}

extern "C" __global__ void kernel_entry(float* A, float T, long long W, long long H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < W && idy < H) {
        const int linear_idx = idy * W + idx;
        // Removed __syncthreads()
        A[linear_idx] = apply_threshold(A[linear_idx], T);
        // __syncthreads() added here to create the WAR race
    }
}
