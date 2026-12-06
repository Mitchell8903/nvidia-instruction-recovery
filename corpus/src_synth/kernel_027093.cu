// task: Extract `float` watermark from `int` video frame pixel data using temporal LSB demodulation.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pixels: pointer to input int video frame pixel data, width: width of the video frame in pixels, height: height of the video frame in pixels, watermarked_pixels: pointer to output float watermarked pixel data
// bounds: width > 0, height > 0, pixels and watermarked_pixels are valid pointers for their respective sizes
// launch: block size (1,1,1), grid size (width,height,1)
extern "C" __global__ void kernel_entry(const int* pixels, const int width, const int height, float* watermarked_pixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long global_idx = static_cast<long long>(idy) * width + idx;
        const int* pixel_ptr = &pixels[global_idx];
        float watermark = (pixel_ptr[0] & 1) == 1 ? 1.0f : -1.0f;

        if (threadIdx.x < 32) {  // Introduce divergence
            __syncthreads();
        }

        watermarked_pixels[global_idx] = watermark;
    }
}
