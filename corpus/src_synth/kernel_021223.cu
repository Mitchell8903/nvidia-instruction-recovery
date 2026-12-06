// task: Update target policy network parameters by copying (float, out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data - pointer to source data in device memory
// bounds: src_data is always a valid pointer, has at least size bytes
// launch: gridDim.x * blockDim.x equals or exceeds size / sizeof(float)

extern "C" __global__ void kernel_entry(const float* src_data, float* dst_data, size_t size) {
    // Calculate the index for this thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx < size) {
        // Copy data from source to destination
        dst_data[idx] = src_data[idx];
    }

    __syncthreads();
}
