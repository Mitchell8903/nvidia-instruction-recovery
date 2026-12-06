// task: Apply 3D mask to seismic volume, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input seismic volume (float*), out: output seismic volume (float*), mask: mask volume (char*), dimX: size of x dimension, dimY: size of y dimension, dimZ: size of z dimension
// bounds: in and out have the same dimensions; mask is 0 or 1
// launch: grid stride loop required

__device__ float apply_mask(float value, char mask) {
    return mask ? value : 0.0f;
}

extern "C" __global__ void kernel_entry(float* __restrict__ in, float* __restrict__ out, char* __restrict__ mask, int dimX, int dimY, int dimZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dimX * dimY * dimZ) {
        int x = idx % dimX;
        int y = (idx / dimX) % dimY;
        int z = idx / (dimX * dimY);
        out[idx] = apply_mask(in[idx], mask[z * dimY * dimX + y * dimX + x]); // OOB READ here
    }
}
