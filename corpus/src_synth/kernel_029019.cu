// task: Compute Morton codes for 3D points (float to uint, interleaved bits)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input 3D float coordinates, size - number of points
// bounds: points is a valid array of at least size elements
// launch: gridDim.x * blockDim.x >= size, blockDim.x should be a power of two for efficiency

__device__ uint mortonEncode(float x, float y, float z) {
    uint ix = __float_as_uint(x);
    uint iy = __float_as_uint(y);
    uint iz = __float_as_uint(z);
    
    ix = (ix | (ix << 1)) & 0x55555555;
    ix = (ix | (ix << 2)) & 0x33333333;
    ix = (ix | (ix << 4)) & 0x0f0f0f0f;
    ix = (ix | (ix << 8)) & 0x00ff00ff;
    ix = (ix | (ix << 16));
    
    iy = (iy | (iy << 1)) & 0x55555555;
    iy = (iy | (iy << 2)) & 0x33333333;
    iy = (iy | (iy << 4)) & 0x0f0f0f0f;
    iy = (iy | (iy << 8)) & 0x00ff00ff;
    iy = (iy | (iy << 16));
    
    iz = (iz | (iz << 1)) & 0x55555555;
    iz = (iz | (iz << 2)) & 0x33333333;
    iz = (iz | (iz << 4)) & 0x0f0f0f0f;
    iz = (iz | (iz << 8)) & 0x00ff00ff;
    iz = (iz | (iz << 16));
    
    return ix | (iy << 1) | (iz << 2);
}

extern "C" __global__ void kernel_entry(float* points, uint* codes, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = points[idx];
        float y = points[idx + size]; // Out-of-bounds access here
        float z = points[idx + 2 * size]; // Out-of-bounds access here
        
        codes[idx] = mortonEncode(x, y, z);
    }
}
