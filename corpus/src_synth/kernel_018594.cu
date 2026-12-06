// task: Apply global threshold to 3-channel RGB image (out=avg(in)>T?255:0)
// injection_type: safe

// args:   input_image, output_image, width, height, threshold
// bounds: input_image and output_image are valid pointers; width and height > 0; threshold is a float
// launch: grid-stride loop over all pixels

extern "C" __global__ void kernel_entry(char* input_image, char* output_image, int width, int height, float threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width * 3 + static_cast<long long>(x) * 3;

        float r = static_cast<float>(input_image[idx]) / 255.0f;
        float g = static_cast<float>(input_image[idx + 1]) / 255.0f;
        float b = static_cast<float>(input_image[idx + 2]) / 255.0f;

        float avg = (r + g + b) / 3.0f;

        if (avg > threshold) {
            output_image[idx] = 255;
            output_image[idx + 1] = 255;
            output_image[idx + 2] = 255;
        } else {
            output_image[idx] = 0;
            output_image[idx + 1] = 0;
            output_image[idx + 2] = 0;
        }
    }
}
