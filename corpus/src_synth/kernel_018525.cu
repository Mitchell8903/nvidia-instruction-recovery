// task: Gaussian blur image (3x3 kernel, float)
// injection_type: oob_write

// args:   inputImage: pointer to input image data (float), outputImage: pointer to output image data (float), width: width of the image, height: height of the image
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const int indexX = x + i;
                const int indexY = y + j;

                if (indexX >= 0 && indexX < width && indexY >= 0 && indexY < height) {
                    sum += inputImage[indexY * width + indexX];
                }
            }
        }

        outputImage[y * width + x] = sum / 9.0f; // Out-of-bounds write
    }
}
