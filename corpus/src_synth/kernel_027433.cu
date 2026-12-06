// task: JPEG2000 Tier-1 encoding: refinement pass for code block (context-based coding)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   imgData - input image data, width - image width, height - image height, cbWidth - code block width, cbHeight - code block height, refinementPass - refinement pass number
// bounds: width > 0, height > 0, cbWidth > 0, cbHeight > 0, refinementPass >= 1
// launch: (width + cbWidth - 1) / cbWidth x (height + cbHeight - 1) / cbHeight

extern "C" __global__ void kernel_entry(char* imgData, int width, int height, int cbWidth, int cbHeight, int refinementPass)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Example operation: simple thresholding
    char* pixel = imgData + y * width + x;
    if (*pixel > 128)
        *pixel -= refinementPass * 8;  // OOB WRITE: write to the element one past the allocated range
    else
        *pixel += refinementPass * 4;

    __syncthreads();
}
