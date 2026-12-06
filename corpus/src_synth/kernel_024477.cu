// task: Bicubic 2D image interpolation (float) into a padded output buffer
// injection_type: war_data_race

// args:   input: pointer to input float image, width: int, height: int, output: pointer to padded output float buffer, out_width: int, out_height: int
// bounds: 0 <= x < width and 0 <= y < height for valid pixels in the input
// launch: (out_width + 15) / 16 * (out_height + 15) / 16

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output, int out_width, int out_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    int x0 = max(0, min(x - 1, width - 1));
    int y0 = max(0, min(y - 1, height - 1));
    int x1 = max(0, min(x + 1, width - 1));
    int y1 = max(0, min(y + 1, height - 1));

    float r = (x - x0) * (y - y0);
    float s = (x - x1) * (y - y1);

    float a = input[y0 * width + x0];
    float b = input[y0 * width + x1]; // Swap this line with the following line
    float c = input[y1 * width + x0];
    float d = input[y1 * width + x1];

    output[y * out_width + x] = (a - 3 * b + 3 * c - d) * r * s +
                                (-2 * a + 4 * b - 5 * c + 2 * d) * r +
                                (b - 2 * c + c) * s +
                                (-a + c);
}
