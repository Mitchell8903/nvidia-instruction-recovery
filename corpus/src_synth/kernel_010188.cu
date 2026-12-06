// task: Scale a vector (float) by a constant factor in-place.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float scale_element(float element, float factor) {
    return element * factor;
}

extern "C" __global__ void kernel_entry(float* vec, int n, float factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Grid-stride loop
    for (; idx < static_cast<long long>(n); idx += gridDim.x * blockDim.x) {
        // Remove bounds check
        if (idx >= 0 && idx <= static_cast<long long>(n)) { // OOB READ introduced here
            vec[idx] = scale_element(vec[idx], factor);
        }
    }

    __syncthreads();
}
