// task: Compute form factors using a hemicube approach (float, 5 render passes, view-projection)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* output, int width, int height, char* viewProjection, float* formFactors
// bounds: width > 0, height > 0, viewProjection points to a valid array of 16 floats, formFactors is a pointer to an array capable of holding 5 * width * height floats
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

extern "C" __global__ void kernel_entry(float* output, int width, int height, char* viewProjection, float* formFactors) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_viewProjection[16];

    if (threadIdx.x < 16 && threadIdx.y == 0) {
        shared_viewProjection[threadIdx.x] = ((float*)viewProjection)[threadIdx.x];
    }
    __syncthreads();

    // Calculate form factors using the hemicube approach
    for (int pass = 0; pass < 5; ++pass) {
        const int index = y * width + x;
        output[index] = formFactors[pass * width * height + index];
    }
}
