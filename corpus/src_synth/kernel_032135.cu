// task: Compute average daily demand (float, global memory reduction).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* demands, float* avg_demand) {
    extern __shared__ float shared_demands[];

    int global_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_id < gridDim.x * blockDim.x) {
        shared_demands[threadIdx.x] = demands[global_id];
    } else {
        shared_demands[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_demands[threadIdx.x] += shared_demands[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        avg_demand[0] = shared_demands[0]; // WAW race here
    }
}
