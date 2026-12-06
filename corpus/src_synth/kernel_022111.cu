// task: Evaluate fitness of double chromosomes, performing an element-wise product before summing.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* d_chrom1, const float* d_chrom2, float* d_fit) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    float fitness = 0.0f;
    for (long long i = 0; i < 8; ++i) { // Assuming each chromosome has 8 elements
        fitness += d_chrom1[idx * 8 + i] * d_chrom2[idx * 8 + i];
    }

    // Remove the second __syncthreads() to introduce a RAW race
    // __syncthreads();

    // Write the result to shared memory (if needed, though this is minimal)
    extern __shared__ float s_fitnesses[];
    s_fitnesses[threadIdx.x] = fitness;

    __syncthreads();

    // Reduce within the block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_fitnesses[threadIdx.x] += s_fitnesses[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        d_fit[blockIdx.x] = s_fitnesses[0];
    }
}
