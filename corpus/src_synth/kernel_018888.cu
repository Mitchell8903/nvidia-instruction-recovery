// task: Segment an image based on color texture features (e.g., HSV LBP on `float` image)
// injection_type: raw_data_race

// args:   inputImage: input 3-channel float image in RGB format
// bounds: inputImage dimensions are multiples of block size
// launch: grid-stride loop over pixels, block-size (w,h) must be a power of two

#include <cuda_runtime.h>

__device__ float computeLBP(float* pixel) {
    int r = static_cast<int>(pixel[0]);
    int g = static_cast<int>(pixel[1]);
    int b = static_cast<int>(pixel[2]);

    int lbp = 0;
    for (int i = 0; i < 8; ++i) {
        int nx = (r + 7 - i) % 8;
        int ny = (g + 3 - i) % 8;
        int nz = (b + 1 - i) % 8;
        lbp |= ((pixel[nx] > pixel[i]) << i);
    }
    return static_cast<float>(lbp);
}

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float* pixel = &inputImage[(y * width + x) * 3];
        __syncthreads(); // Removed here
        float lbpValue = computeLBP(pixel);
        outputImage[(y * width + x)] = lbpValue;
    }
}
