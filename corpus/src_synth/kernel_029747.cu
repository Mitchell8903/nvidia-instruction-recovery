// task: JFA propagation using shared memory for local pixel data (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_image: input image data (float), dst_image: output image data (float), width: width of the image, height: height of the image
// bounds: width and height are positive integers
// launch: grid stride loop, shared memory for local pixel data

__device__ float apply_filter(float* local_data, int filter_size) {
    // Example filter application, replace with actual filtering logic
    return local_data[filter_size / 2];
}

extern "C" __global__ void kernel_entry(const float* src_image, float* dst_image, int width, int height, float* shared_mem) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float local_data[16]; // Adjust size based on filter requirements

    int shared_idx = threadIdx.x * 4; // Assuming 4 threads per pixel

    if (idx < width - 2 && idy < height - 2) {
        for (int i = 0; i <= 3; ++i) { // Change to i <= 3
            local_data[shared_idx + i] = src_image[(idy * width + idx + i) * 3];
        }
    }

    __syncthreads();

    if (idx >= width - 1 || idy >= height - 1) return;

    float result = apply_filter(&local_data[shared_idx], 3);

    dst_image[(idy * width + idx) * 3] = result;
}
