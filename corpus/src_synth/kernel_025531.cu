// task: Impute missing values with mean (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float compute_mean(float* data, int size) {
    float sum = 0;
    for (int i = 0; i < size; ++i) {
        if (data[i] != -1.0f) {
            sum += data[i];
        }
    }
    return sum / __popc(__ballot_sync(0xFFFFFFFF, data[threadIdx.x * blockDim.x + blockIdx.x * blockDim.y * blockDim.z + threadIdx.y * blockDim.z + threadIdx.z] != -1.0f));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    __shared__ float shared_data[256];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        shared_data[threadIdx.x] = input[idx];
    }
    // Remove the synchronization barrier
    // __syncthreads();

    if (threadIdx.x == 0) {
        float mean = compute_mean(shared_data, blockDim.x);
        for (int i = 0; i < blockDim.x && idx + i < size; ++i) {
            output[idx + i] = shared_data[i] != -1.0f ? shared_data[i] : mean;
        }
    }
}
