// task: Electric vehicle charging station load aggregation (float sum over a region)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* loads - pointer to array of electric vehicle charging loads
// bounds: gridDim.x * blockDim.x * sizeof(float) <= size of loads array
// launch: can handle varying grid and block sizes, ensuring all elements are processed

extern "C" __global__ void kernel_entry(float* loads) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (long long i = idx; i < (long long)gridDim.x * blockDim.x; i += gridDim.x * blockDim.x) {
        sum += loads[i];
    }

    __shared__ float shared_sum[128];
    shared_sum[threadIdx.x] = sum;
    // Removed the syncthreads here to introduce a race

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        loads[idx / blockDim.x * blockDim.x] = shared_sum[0];
    }
}
