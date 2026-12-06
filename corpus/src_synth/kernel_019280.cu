// task: Inverse depth conversion (float disparity to float inverse depth)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_ptr - pointer to input disparity array
//        id_ptr - pointer to output inverse depth array
//        width - width of the image in pixels
//        height - height of the image in pixels
// bounds: 0 <= x < width and 0 <= y < height for valid indices
// launch: block size must be at least (16, 16)

__device__ float disparity_to_inverse_depth(float disparity) {
    return 1.0f / disparity;
}

extern "C" __global__ void kernel_entry(const float* d_ptr, float* id_ptr, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        const float disparity = d_ptr[idx];
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        id_ptr[idx] = disparity_to_inverse_depth(disparity);
    }
}
