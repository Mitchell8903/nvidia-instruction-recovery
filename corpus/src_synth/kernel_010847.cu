// task: Aggregate credit losses per scenario (float, atomic update to global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *losses: array of credit losses
// bounds: none; grid-stride loop
// launch: blockDim.x = 128, blockDim.y = 1, blockDim.z = 1, gridDim.x * blockDim.x >= size, gridDim.y = 1, gridDim.z = 1
extern "C" __global__ void kernel_entry(float *losses) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long size = gridDim.x * blockDim.x;

    if (tid >= size) return;

    __shared__ float shared_sum[256];
    float local_sum = 0.0f;

    for (long long i = tid; i <= size; i += blockDim.x) { // Change to `i <= size`
        atomicAdd(&local_sum, losses[i]); // Change to `losses[i]`
    }

    shared_sum[threadIdx.x] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&losses[blockIdx.x], shared_sum[0]);
    }
}
