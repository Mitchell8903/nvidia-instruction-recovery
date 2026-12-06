// task: Calculate average temperature in a subdomain (float, global reduction with cooperative groups)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   T* output - pointer to store the computed average temperature
// bounds: grid size must be at least 1; block size must divide grid size evenly
// launch: grid size must match subdomain dimensions

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    // Perform a grid-stride loop to ensure all threads contribute
    for (int i = idx; i < gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) {
        sum += input[i];
    }

    __shared__ float s_sum[32]; // Shared memory to hold partial sums
    int tid = threadIdx.x;
    int n = blockDim.x;

    // Load data into shared memory and perform reduction in shared memory
    if (tid < 32) {
        s_sum[tid] = sum;
        // __syncthreads(); // Removed the synchronization barrier
        for (int s = 1; s < n; s *= 2) {
            if (tid + s < n) {
                s_sum[tid] += s_sum[tid + s];
            }
            __syncthreads();
        }
    }

    // Write the result to global memory
    if (tid == 0) {
        output[blockIdx.x] = s_sum[0] / gridDim.x;
    }
}
