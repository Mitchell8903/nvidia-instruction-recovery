// task: Generate a signed distance field from a binary volume (int8 to float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   volumeData: input 3D binary volume (int8), dims: dimensions of the volume (int)
// bounds: volumeData is assumed to be a valid 3D array with at least dims.x * dims.y * dims.z elements
// launch: gridDim and blockDim should cover the entire volume without overlap

extern "C" __global__ void kernel_entry(int8_t* volumeData, int* dims) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dims[0] || y >= dims[1] || z >= dims[2]) return;

    int8_t value = volumeData[z * dims[1] * dims[0] + y * dims[0] + x];
    float sdf = (value == 0) ? -1.0f : 1.0f;

    // Write the signed distance field value to global memory
    __shared__ float sharedSDF;
    sharedSDF = sdf;
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        volumeData[z * dims[1] * dims[0] + y * dims[0] + x] = static_cast<int8_t>(sharedSDF);
    }
}
