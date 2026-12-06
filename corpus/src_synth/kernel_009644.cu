// task: Calculate the maximum intensity of a peak within a region (float, warp reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - input array of intensities, int size - number of elements in the array
// bounds: size > 0, data is valid for [0, size)
// launch: grid-stride loop required, block size must be power of 2

extern "C" __global__ void kernel_entry(float* data, int size) {
    // Calculate global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check bounds
    if (idx >= size) return;
    
    // Load shared memory
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = data[idx];
    __syncthreads();
    
    // Warp reduction to find maximum intensity
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_data[threadIdx.x] = max(s_data[threadIdx.x], s_data[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    
    // Write result to global memory
    if (threadIdx.x == 0) {
        data[blockIdx.x] = s_data[0];
    }
}
