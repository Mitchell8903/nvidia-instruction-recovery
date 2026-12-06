// task: Perform statistical backtesting of VaR (float, count breaches against threshold)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input data array (float)
// bounds: data must be allocated and initialized before kernel launch
// launch: grid size = ceil(count / blockDim.x), block size = blockDim.x

__device__ float calculateVaR(float* data, int count, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return 0.0f;

    float value = data[idx];
    if (value < threshold) return 1.0f;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* result, float* data, int count, float threshold) {
    extern __shared__ float shared_data[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Load data into shared memory
    shared_data[threadIdx.x] = calculateVaR(data, count, threshold);
    
    // Move syncthreads before the read phase to introduce race condition
    __syncthreads();

    // Reduce sum in shared memory
    int s = blockDim.x / 2;
    while (s > 0) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        s >>= 1;
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        result[blockIdx.x] = shared_data[0];
    }
}
