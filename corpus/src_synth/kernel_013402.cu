// task: Apply color transfer from a source image to a target image (RGBA float4)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   srcImg (src image), tgtImg (tgt image), width (image width), height (image height)
// bounds: srcImg and tgtImg must be valid pointers to device memory, dimensions must be positive integers.
// launch: grid-stride loop over all pixels, each thread handles one pixel.

extern "C" __global__ void kernel_entry(float4* srcImg, float4* tgtImg, int width, int height) {
    long long idx = (blockIdx.y * blockDim.y + threadIdx.y) * width + blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= width * height) return;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    
    tgtImg[idx] = srcImg[idx];
}
