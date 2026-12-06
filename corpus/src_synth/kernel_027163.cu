// task: Embed `half` watermark into `int8` image using a template-based approach for robustness to geometric attacks.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src (input int8 image), dest (output int8 image with watermark), watermark (template for watermark)
// bounds: src and dest must have the same dimensions, watermark template must fit within one pixel
// launch: grid-stride loop over pixels, shared memory not used

extern "C" __global__ void kernel_entry(char* src, char* dest, float* watermark) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= blockDim.x * gridDim.x || y >= blockDim.y * gridDim.y) return;

    long long idx = (long long)y * blockDim.x * gridDim.x + x;

    // Embed watermark into each pixel
    dest[idx] = src[idx];
    __syncthreads();  // Removed the synchronization barrier here to introduce a race condition
    dest[idx] += static_cast<char>(watermark[(idx % 4) / 2]);
}
