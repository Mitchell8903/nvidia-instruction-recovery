// task: Compute gradient for 2D Conv weights (dW) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_data: input image data, dW: output gradient weights, filter_size: size of the convolutional filter
// bounds: img_width and img_height are multiples of block width and height
// launch: (img_width / blockDim.x) * (img_height / blockDim.y)
extern "C" __global__ void kernel_entry(float* img_data, float* dW, int filter_size, int img_width, int img_height, int num_channels) {
    const int filter_radius = filter_size / 2;
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < img_width && y < img_height) {
        for (int c = 0; c < num_channels; ++c) {
            float grad = 0.0f;
            for (int fx = -filter_radius; fx <= filter_radius; ++fx) {
                for (int fy = -filter_radius; fy <= filter_radius; ++fy) {
                    long long img_idx = y * img_width * num_channels + x * num_channels + c +
                                        fy * img_width * num_channels + fx * num_channels;
                    if (img_idx >= 0 && img_idx < img_width * img_height * num_channels) {
                        grad += img_data[img_idx];
                    }
                }
            }
            long long dw_idx = y * filter_size * filter_size + x * filter_size + c;
            if (threadIdx.x % 2 == 0) { // Divergent condition
                __syncthreads();
            }
            dW[dw_idx] = grad / (filter_size * filter_size);
        }
    }
}
