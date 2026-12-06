// task: JFA initialization: mark site pixels with double coordinates and int ID.
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputImage: char* - input image data, float2* - output pixel coordinates, int* - output pixel IDs
// bounds: inputImage is accessible in global memory; output arrays are allocated but not initialized
// launch: grid-stride loop, block size must be 1x1x1

__device__ void markSitePixels(const char* __restrict__ inputImage, float2* __restrict__ coordinates, int* __restrict__ ids) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    // Example: mark every pixel with coordinates and ID
    coordinates[idx] = make_float2(static_cast<float>(idx), static_cast<float>(idx));
    ids[idx] = static_cast<int>(idx);
}

extern "C" __global__ void kernel_entry(const char* inputImage, float2* coordinates, int* ids) {
    markSitePixels(inputImage, coordinates, ids);
}
