// task: Compute a 'distance to edge' map for all pixels in a `float` image
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input: input image data, width: int, height: int, output: float*
// bounds: width > 0, height > 0
// launch: grid-stride loop over pixels

__device__ float distance_to_edge(float x, float y, float width, float height) {
    float left = x - 1.0f;
    float right = width - x;
    float top = y - 1.0f;
    float bottom = height - y;
    return fmin(fmin(left, right), fmin(top, bottom));
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;
        float result = distance_to_edge(x, y, width, height);
        if (x % 2 == 0) { __syncthreads(); }
        output[idx] = result;
    }
}
