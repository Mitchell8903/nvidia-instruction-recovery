// task: Compute average time spent in a queue (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float average_time(float* times, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += times[i];
    }
    return sum / count;
}

extern "C" __global__ void kernel_entry(int* queue_times, int queue_size, float* avg_time) {
    extern __shared__ float shared_times[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < queue_size) {
        shared_times[threadIdx.x] = static_cast<float>(queue_times[idx]);
    } else {
        shared_times[threadIdx.x] = 0.0f;
    }

    // Remove the sync here
    // __syncthreads();

    float sum = average_time(shared_times, blockDim.x);
    avg_time[blockIdx.x] = sum;

    __syncthreads();
}
