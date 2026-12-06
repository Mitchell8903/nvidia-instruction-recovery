// task: Compute average coefficient value across all 1D subbands (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* data - input array of coefficients
// bounds: none, assumes data is allocated and accessible
// launch: grid-stride loop, block size multiple of 256

extern "C" __global__ void kernel_entry(float* data, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float sum = 0.0f;
    for (int i = idx; i < num_elements; i += gridDim.x * blockDim.x) {
        sum += data[i];
    }

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    // Removed __syncthreads() here to introduce RAW race

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        data[blockIdx.x * blockDim.x] = shared_sum[0];
    }
}
