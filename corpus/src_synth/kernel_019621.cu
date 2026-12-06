// task: Apply Cauchy loss function to reprojection errors (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   errors - input reprojection errors (N)
// bounds: N > 0
// launch: grid stride loop, N must be a multiple of blockDim.x

__device__ float cauchy_loss(float error) {
    return atan(error);
}

extern "C" __global__ void kernel_entry(float* errors, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    // Remove this __syncthreads()
    errors[idx] = cauchy_loss(errors[idx]);
}
