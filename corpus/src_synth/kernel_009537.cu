// task: Generate a m/z-RT feature list with intensity for each feature (float, atomic accumulation)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mz_list, float* rt_list, float* intensities, int num_features, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_features) return;

    // Initialize shared memory
    extern __shared__ float shared_intensities[];
    int local_idx = threadIdx.x;
    if (local_idx < num_features) {
        shared_intensities[local_idx] = 0.0f;
    }
    __syncthreads();

    // Atomic accumulation of intensities above threshold
    if (intensities[idx] > threshold) {
        atomicAdd(&shared_intensities[idx], intensities[idx]);
    }

    __syncthreads();

    // Write result back to global memory
    if (local_idx == 0) {
        intensities[idx] = shared_intensities[idx];
    }
}
