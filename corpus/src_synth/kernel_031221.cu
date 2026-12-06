// task: Copy 3D saturation array (float, out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input 3D array of floats, dst: output 3D array of floats, dims: dimensions (x, y, z)
// bounds: src and dst must be properly allocated and accessible with the given dimensions
// launch: grid stride loop; x, y, z are global indices

__device__ float saturate(float value) {
    return max(0.0f, min(1.0f, value));
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int3 dims) {
    long long index = (blockIdx.z * blockDim.z + threadIdx.z) * dims.x * dims.y +
                     (blockIdx.y * blockDim.y + threadIdx.y) * dims.x +
                     blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index <= dims.x * dims.y * dims.z) { // Removed bounds check
        dst[index] = saturate(src[index]); // OOB read here
    }
}
