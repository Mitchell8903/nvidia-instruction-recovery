// task: 3D JFA using texture memory for input and global memory for output (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_ptr - pointer to input data
// bounds: input data is a 3D array of floats with dimensions x, y, z
// launch: grid stride loop over all elements

__device__ float interpolate(float* texture, int ix, int iy, int iz) {
    return (texture[ix + iy * blockDim.x + iz * blockDim.y * blockDim.z] +
            texture[ix + 1 + iy * blockDim.x + iz * blockDim.y * blockDim.z]) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* out_ptr, float* in_texture, int x, int y, int z) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                    (blockIdx.y * blockDim.y + threadIdx.y) * gridDim.x * blockDim.x +
                    (blockIdx.z * blockDim.z + threadIdx.z) * gridDim.x * blockDim.y;
    if (idx < x * y * z) {
        int ix = idx % x;
        int iy = (idx / x) % y;
        int iz = idx / (x * y);
        float interpolated_value = interpolate(in_texture, ix, iy, iz);
        // Injected vulnerability: plain non-atomic write instead of atomicWrite
        out_ptr[idx] = interpolated_value;  // WAW race introduced here
    }
}
