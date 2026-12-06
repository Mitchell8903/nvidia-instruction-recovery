// task: Select a subset of paths (float) based on a boolean mask in global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float mask_select(float value, bool mask) {
    return mask ? value : 0.0f;
}

extern "C" __global__ void kernel_entry(float* paths, bool* mask, float* selected_paths, int num_paths) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < num_paths) {
        // Remove the synchronization barrier here
        selected_paths[index] = mask_select(paths[index], mask[index]);
        __syncthreads();  // Move this barrier after the write
    }
}
