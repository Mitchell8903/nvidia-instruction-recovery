// task: Evaluate objective function for history matching (double, sum of squares, global reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   y_true: pointer to true values (float)
//         y_pred: pointer to predicted values (float)
//         weights: pointer to weight values (float)
//         n: number of elements in each array (int)
// bounds: 0 <= i < n for valid indices
// launch: gridDim.x * blockDim.x should be >= n

extern "C" __global__ void kernel_entry(const float* y_true, const float* y_pred, const float* weights, int n) {
    __shared__ float shared_sum[128];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_sum = 0.0f;

    if (idx < n) {
        local_sum += weights[idx] * (y_true[idx] - y_pred[idx]) * (y_true[idx] - y_pred[idx]);
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, s);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_sum[blockIdx.x] = local_sum;
    }

    __syncthreads();

    if (blockIdx.x == 0) {
        float global_sum = 0.0f;
        for (int i = 0; i < blockDim.x / 128; ++i) {
            global_sum += shared_sum[i];
        }
        global_sum += __shfl_down_sync(0xFFFFFFFF, global_sum, blockDim.x / 128);
        if (threadIdx.x == 0) {
            // Write the result to a global memory location or use it as needed
            // For example, atomicAdd(result_ptr, global_sum);
        }
    }
}
