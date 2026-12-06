// task: Calculate a global median for retention time alignment (float, warp reduction, sort)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float find_median(float *data, int size) {
    __shared__ float shared_data[128];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        shared_data[tid] = data[i];
    } else {
        shared_data[tid] = 0.0f; // Pad with zeros for out-of-bounds indices
    }
    __syncthreads();

    // Warp reduction to find the median
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    // Sort the data within the block
    for (int stride = 2; stride <= blockDim.x; stride *= 2) {
        int mid = stride / 2;
        if (tid < mid && tid + mid < blockDim.x) {
            if (shared_data[tid] > shared_data[tid + mid]) {
                float temp = shared_data[tid];
                shared_data[tid] = shared_data[tid + mid];
                shared_data[tid + mid] = temp;
            }
        }
        __syncthreads();
    }

    // Find the median
    int median_index = blockDim.x / 2;
    return shared_data[median_index];
}

extern "C" __global__ void kernel_entry(float *data, float *result, int size) {
    __shared__ float local_median[128];
    int tid = threadIdx.x;

    if (tid < 128) {
        local_median[tid] = find_median(data + blockIdx.x * blockDim.x * 128 + tid * 128, 128);
    }
    // Remove the following __syncthreads()
    // __syncthreads();

    // Reduce the medians to a single value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            local_median[tid] += local_median[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *result = local_median[0];
    }
}
