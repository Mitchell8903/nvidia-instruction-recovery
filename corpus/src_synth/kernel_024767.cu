// task: Compute R-squared per output dimension for float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   y_true: ground truth values (float*), y_pred: predicted values (float*), n_samples: number of samples (int), n_outputs: number of outputs per sample (int)
// bounds: 0 <= i < n_samples, 0 <= j < n_outputs
// launch: gridDim.x * blockDim.x >= n_samples and gridDim.y * blockDim.y >= n_outputs

__device__ float rsquared(float true_val, float pred_val) {
    return (true_val - pred_val) * (true_val - pred_val);
}

extern "C" __global__ void kernel_entry(float* y_true, float* y_pred, float* output, int n_samples, int n_outputs) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < n_samples && idy < n_outputs) {
        __shared__ float shared_y_true[16];
        __shared__ float shared_y_pred[16];

        int tx = threadIdx.x % 16;
        int ty = threadIdx.y % 16;
        int bx = blockIdx.x * blockDim.x / 16;
        int by = blockIdx.y * blockDim.y / 16;

        shared_y_true[ty * 16 + tx] = y_true[idx * n_outputs + idy];
        shared_y_pred[ty * 16 + tx] = y_pred[idx * n_outputs + idy];

        __syncthreads();

        float ssr = 0.0f;
        float sst = 0.0f;

        for (int i = ty; i < n_outputs; i += blockDim.y) {
            float true_val = shared_y_true[i];
            float pred_val = shared_y_pred[i];

            if (idx == 0) {
                ssr += rsquared(true_val, pred_val); // Removed atomicAdd
            }

            sst += (true_val - __fadd_rn(__fmul_rn(true_val, __frsqrt_rn(n_samples)), __fmul_rn(__frsqrt_rn(n_samples), true_val))) * (true_val - __fadd_rn(__fmul_rn(true_val, __frsqrt_rn(n_samples)), __fmul_rn(__frsqrt_rn(n_samples), true_val)));
        }

        __shared__ float shared_ssr[16];
        __shared__ float shared_sst[16];

        shared_ssr[ty * 16 + tx] = ssr;
        shared_sst[ty * 16 + tx] = sst;

        for (int s = blockDim.y / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (ty < s) {
                shared_ssr[ty * 16 + tx] += shared_ssr[(ty + s) * 16 + tx];
                shared_sst[ty * 16 + tx] += shared_sst[(ty + s) * 16 + tx];
            }
        }

        __syncthreads();

        if (ty == 0 && bx == 0 && by == 0) {
            output[idy] = shared_ssr[tx] / shared_sst[tx];
        }
    }
}
