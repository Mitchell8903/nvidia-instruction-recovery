// task: Segment `int8` image by `K` intensity levels using a simple quantizer
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img_data - input image data as int8_t pointer, width - image width, height - image height, K - number of intensity levels
// bounds: 0 <= width, height <= 16384, 1 <= K <= 256, img_data points to a valid block of memory
// launch: grid-stride loop over pixels, each thread handles one pixel

extern "C" __global__ void kernel_entry(int8_t* img_data, int width, int height, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = idx; i <= width * height; i += stride) { // Change '<' to '<='
        int8_t pixel = img_data[i]; // No change here, but the loop now goes one past the end
        int8_t quantized_pixel = static_cast<int8_t>(pixel / ((256 + K - 1) / K));
        img_data[i] = quantized_pixel;
    }
}
