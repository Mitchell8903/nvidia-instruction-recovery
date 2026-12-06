// task: Evaluate demand forecast accuracy (float, RMSE, MAE, fused ops).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   actuals: [n] actual forecast values
//        forecasts: [n] predicted forecast values
//        n: number of elements in both arrays
// bounds: 0 <= i < n for all accesses
// launch: grid-stride loop with block size (256, 1)
extern "C" __global__ void kernel_entry(float* actuals, float* forecasts, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float error = actuals[idx] - forecasts[idx];
    float squared_error = error * error;
    float absolute_error = fabsf(error);

    // Shared memory to accumulate RMSE and MAE
    __shared__ float shared_rmse[256];
    __shared__ float shared_mae[256];

    shared_rmse[threadIdx.x] = 0.0f;
    shared_mae[threadIdx.x] = 0.0f;

    // Accumulate RMSE and MAE in shared memory
    atomicAdd(&shared_rmse[threadIdx.x], squared_error);
    atomicAdd(&shared_mae[threadIdx.x], absolute_error);

    if (threadIdx.x < 128) {
        __syncthreads();
        shared_rmse[threadIdx.x] += shared_rmse[threadIdx.x + 128];
        shared_mae[threadIdx.x] += shared_mae[threadIdx.x + 128];
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        __syncthreads();
        shared_rmse[threadIdx.x] += shared_rmse[threadIdx.x + 64];
        shared_mae[threadIdx.x] += shared_mae[threadIdx.x + 64];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        __syncthreads();
        shared_rmse[threadIdx.x] += shared_rmse[threadIdx.x + 32];
        shared_mae[threadIdx.x] += shared_mae[threadIdx.x + 32];
    }
    __syncthreads();

    // Sum up block-level accumulators to warp-level accumulator
    if (threadIdx.x < 16) {
        __syncthreads();
        shared_rmse[threadIdx.x] += shared_rmse[threadIdx.x + 8];
        shared_mae[threadIdx.x] += shared_mae[threadIdx.x + 8];
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        __syncthreads();
        shared_rmse[threadIdx.x] += shared_rmse[threadIdx.x + 4];
        shared_mae[threadIdx.x] += shared_mae[threadIdx.x + 4];
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        __syncthreads();
        shared_rmse[threadIdx.x] += shared_rmse[threadIdx.x + 2];
        shared_mae[threadIdx.x] += shared_mae[threadIdx.x + 2];
    }
    __syncthreads();
    if (threadIdx.x < 2) {
        __syncthreads();
        shared_rmse[threadIdx.x] += shared_rmse[threadIdx.x + 1];
        shared_mae[threadIdx.x] += shared_mae[threadIdx.x + 1];
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(&actuals[n], sqrtf(shared_rmse[0]));
        atomicAdd(&forecasts[n], shared_mae[0]);
    }
}
