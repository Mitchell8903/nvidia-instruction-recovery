// task: Compute Canny edge detector: Hysteresis Thresholding (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data, float* [gridDim.x * blockDim.x]
// bounds: input width and height are multiples of blockDim.x
// launch: gridDim.x = gridDim.y = 1, blockDim.x = blockDim.y = 32

extern "C" __global__ void kernel_entry(float* input, float lowThresh, float highThresh) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * blockDim.x) return;

    float pixel = input[idx];
    bool isStrongEdge = pixel > highThresh;
    bool isWeakEdge = pixel > lowThresh && !isStrongEdge;

    __shared__ float sharedMem[32][32];

    int x = threadIdx.x;
    int y = threadIdx.y;
    if (idx < blockDim.x * blockDim.x) {
        sharedMem[x][y] = input[idx];
        __syncthreads();
    }

    bool isEdge = false;
    if (x > 0 && x < blockDim.x - 1 && y >= 0 && y < blockDim.y) { // Changed from y < blockDim.y - 1 to y < blockDim.y
        float sum = sharedMem[x-1][y-1] + sharedMem[x-1][y] + sharedMem[x-1][y+1] +
                    sharedMem[x][y-1]   +           sharedMem[x][y+1]   +
                    sharedMem[x+1][y-1] + sharedMem[x+1][y] + sharedMem[x+1][y+1];
        isEdge = isStrongEdge || (isWeakEdge && sum > 0);
    }

    if (idx < blockDim.x * blockDim.y) {
        input[idx] = isEdge ? pixel : 0.0f;
    }
}
