// task: Calculate the distribution of vehicle speeds (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define BINS 256

__device__ float clamp(float value, float min, float max) {
    return fminf(fmaxf(value, min), max);
}

extern "C" __global__ void kernel_entry(float* speeds, int n, float min_speed, float max_speed, int* histogram) {
    __shared__ int shared_histogram[BINS];

    int tid = threadIdx.x;
    int bin_id;

    // Initialize shared memory
    if (tid < BINS) {
        shared_histogram[tid] = 0;
    }
    __syncthreads();

    // Calculate global index
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Clamp and normalize speed to bin id
    if (global_idx < n) {
        float clamped_speed = clamp(speeds[global_idx], min_speed, max_speed);
        bin_id = (int)((clamped_speed - min_speed) / (max_speed - min_speed) * BINS);
        atomicAdd(&shared_histogram[bin_id], 1);
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }

    // Reduce shared histogram to global
    if (tid < BINS) {
        int offset = blockDim.x;
        while (offset > 0) {
            if (tid < offset) {
                shared_histogram[tid] += shared_histogram[tid + offset];
            }
            __syncthreads();
            offset >>= 1;
        }

        // Write result to global memory
        if (tid == 0) {
            histogram[blockIdx.x * BINS + tid] = shared_histogram[tid];
        }
    }
}
