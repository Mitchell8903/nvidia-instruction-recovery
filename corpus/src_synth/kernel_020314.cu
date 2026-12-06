// task: Update a histogram of radial distances using atomic adds on shared memory (float, atomicAdd)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   distances - input float array of radial distances, hist - output histogram array, bins - number of bins
// bounds: distances is a valid pointer to an array of size at least n, hist is a valid pointer to an array of size at least bins
// launch: grid size and block size as per CUDA best practices

__device__ void atomic_add_shared(float* smem, float value) {
    int idx = threadIdx.x;
    smem[idx] += value;
    // __syncthreads();  // Removed syncthreads here to introduce WAR race
}

extern "C" __global__ void kernel_entry(float* distances, int* hist, int n, int bins) {
    extern __shared__ float shared_hist[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (tid < bins) {
        shared_hist[tid] = 0.0f;
    }
    __syncthreads();

    for (int i = bid; i * blockDim.x + tid < n; i += gridDim.x) {
        float distance = distances[i * blockDim.x + tid];
        int bin_idx = static_cast<int>(distance / (1.0f / bins));
        if (bin_idx >= 0 && bin_idx < bins) {
            atomic_add_shared(&shared_hist[bin_idx], 1.0f);
        }
    }

    // __syncthreads();  // Removed syncthreads here to introduce WAR race

    for (int i = tid; i < bins; i += blockDim.x) {
        int global_bin_idx = bid * blockDim.x + i;
        if (global_bin_idx < bins) {
            atomicAdd(&hist[global_bin_idx], static_cast<int>(shared_hist[i]));
        }
    }
}
