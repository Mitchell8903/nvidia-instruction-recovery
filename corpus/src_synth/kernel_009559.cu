// task: Apply a log2 transformation to reporter ion intensities (float, fused operation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *reporter_intensities - input array of ion intensities
// bounds: gridDim.x * blockDim.x <= size
// launch: one block per intensity, with each thread processing one intensity

extern "C" __global__ void kernel_entry(float *reporter_intensities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x && threadIdx.x % 2 == 0) {
        reporter_intensities[idx] = log2f(reporter_intensities[idx]);
    }
    __syncthreads();
}
