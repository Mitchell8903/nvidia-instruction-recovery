// task: Merge separate direct and indirect lighting passes into final image (float4, weighted sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   imgDirect : output image (float4), wDirect : weight for direct lighting (float)
//         imgIndir  : input image from indirect pass (float4), wIndir  : weight for indirect lighting (float)
// bounds: imgDirect and imgIndir have the same dimensions
// launch: 1D block of threads, grid stride loop over pixels

extern "C" __global__ void kernel_entry(float4* imgDirect, float wDirect,
                                       const float4* imgIndir, float wIndir) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= blockDim.x || y >= blockDim.y) return;

    int width = gridDim.x * blockDim.x;
    long long idx = static_cast<long long>(y) * width + x;

    // Ensure shared memory is initialized before reading
    __shared__ float4 sharedImgDirect[16][16];
    __shared__ float4 sharedImgIndir[16][16];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Load data into shared memory
    if (x < width && y < blockDim.y) {
        sharedImgDirect[ty][tx] = imgDirect[idx];
        sharedImgIndir[ty][tx] = imgIndir[idx];
    }

    // Remove the synchronization barrier to introduce WAR race
    // __syncthreads();

    // Perform weighted sum in shared memory
    float4 result;
    result.x = (sharedImgDirect[ty][tx].x * wDirect) + (sharedImgIndir[ty][tx].x * wIndir);
    result.y = (sharedImgDirect[ty][tx].y * wDirect) + (sharedImgIndir[ty][tx].y * wIndir);
    result.z = (sharedImgDirect[ty][tx].z * wDirect) + (sharedImgIndir[ty][tx].z * wIndir);
    result.w = (sharedImgDirect[ty][tx].w * wDirect) + (sharedImgIndir[ty][tx].w * wIndir);

    // Write back to global memory
    if (x < width && y < blockDim.y) {
        imgDirect[idx] = result;
    }
}
