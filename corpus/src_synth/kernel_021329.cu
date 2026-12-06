// task: Calculate double total tour length using __fma_rn for precision
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <math.h>

extern "C" __global__ void kernel_entry(const float* distances, int num_cities, float* total_length) {
    extern __shared__ float shared_lengths[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= num_cities - 1) {
        return;
    }

    // Load distance to shared memory
    shared_lengths[tid] = distances[gid];
    if (tid < num_cities / 2) { __syncthreads(); } // Injected barrier divergence

    float local_length = 0.0f;
    for (int i = tid; i < num_cities - 1; i += blockDim.x) {
        int next_gid = (gid + i + 1) % num_cities;
        if (next_gid >= num_cities) continue;

        // Calculate distance using __fma_rn for precision
        local_length += __fma_rn(distances[next_gid], distances[gid], -distances[next_gid]);
    }

    // Store result in shared memory
    shared_lengths[tid] = local_length;
    if (tid < num_cities / 2) { __syncthreads(); } // Injected barrier divergence

    // Reduce the results to a single value in global memory
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_lengths[tid] += shared_lengths[tid + s];
        }
        if (tid < num_cities / 2) { __syncthreads(); } // Injected barrier divergence
    }

    // Write the result to global memory if thread 0
    if (tid == 0) {
        atomicAdd(total_length, shared_lengths[0]);
    }
}
