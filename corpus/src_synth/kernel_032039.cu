// task: Calculate average speed for different vehicle classes (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define VEHICLE_CLASSES 3

extern "C" __global__ void kernel_entry(float* speeds, float* averages, int num_vehicles) {
    __shared__ float shared_speeds[VEHICLE_CLASSES];
    int class_id = blockIdx.x % VEHICLE_CLASSES;
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_idx < num_vehicles) {
        shared_speeds[threadIdx.x] = speeds[global_idx];
    } else {
        shared_speeds[threadIdx.x] = 0.0f; // Initialize unused elements to avoid race conditions
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    float sum = 0.0f;
    for (int i = threadIdx.x; i < blockDim.x; ++i) {
        sum += shared_speeds[i];
    }

    int active_threads = blockDim.x - num_vehicles % blockDim.x;
    if (threadIdx.x < active_threads) {
        averages[class_id] += sum / active_threads;
    }
}
