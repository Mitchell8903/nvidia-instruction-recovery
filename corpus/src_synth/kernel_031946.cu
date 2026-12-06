// task: Collect average vehicle acceleration data (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateAverage(float* data, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += data[i];
    }
    return sum / n;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_avg, int num_entries) {
    // Local memory to store partial sums
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds checking
    if (i < num_entries) {
        sdata[tid] = input_data[i];
    } else {
        sdata[tid] = 0.0f; // Initialize to zero if out of bounds
    }
    __syncthreads();

    // Perform a grid-stride reduction in shared memory
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Perform last-level reduction in global memory
    if (tid < 32) {
        atomicAdd(output_avg, sdata[tid]);
    }
}
