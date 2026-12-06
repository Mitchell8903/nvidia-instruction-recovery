// task: Compute the average velocity gradient on a road segment (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   velocities: float pointer to input velocities
// bounds: velocities is a 1D array of size n_points, where n_points >= 2
// launch: requires at least one block with at least two threads

extern "C" __global__ void kernel_entry(float* velocities, int n_points) {
    if (blockIdx.x * blockDim.x + threadIdx.x < n_points - 1) {
        float velocity_i = velocities[blockIdx.x * blockDim.x + threadIdx.x];
        float velocity_j = velocities[blockIdx.x * blockDim.x + threadIdx.x + 1];
        float gradient = (velocity_j - velocity_i) / (threadIdx.x + 1);
        
        // Store the result in a shared array for reduction
        extern __shared__ float shared_sum[];
        int tid = threadIdx.x;
        shared_sum[tid] = gradient; // WAW data race vulnerability
        __syncthreads();
        
        // Perform reduction to get the average gradient
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_sum[tid] += shared_sum[tid + s];
            }
            __syncthreads();
        }
        
        if (tid == 0) {
            velocities[blockIdx.x * blockDim.x + threadIdx.x] = shared_sum[0] / (blockDim.x - tid);
        }
    }
}
