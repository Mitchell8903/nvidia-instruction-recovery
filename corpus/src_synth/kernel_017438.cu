// task: Compute sum of squared position errors for IK (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos_target: target positions (float)
//         pos_actual: actual positions (float)
//         num_points: number of points to process
// bounds: num_points > 0, pos_target and pos_actual are at least num_points elements each
// launch: grid-stride loop, block size < 1024

__device__ float squared_error(float target, float actual) {
    return (target - actual) * (target - actual);
}

extern "C" __global__ void kernel_entry(const float* pos_target, const float* pos_actual, int num_points, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float error = squared_error(pos_target[idx], pos_actual[idx]);
    __syncthreads();

    extern __shared__ float shared_errors[];
    shared_errors[threadIdx.x] = error;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_errors[threadIdx.x] += shared_errors[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && blockIdx.x % 2 == 0) { // Introduce divergence here
        atomicAdd(output, shared_errors[0]);
    }
}
