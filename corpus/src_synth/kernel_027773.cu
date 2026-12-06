// task: Rescale frame to arbitrary resolution (bicubic, float, texture read)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_frame: pointer to input frame data in GPU memory
//         output_frame: pointer to output frame data in GPU memory
//         input_width: width of input frame
//         input_height: height of input frame
//         output_width: width of output frame
//         output_height: height of output frame
// bounds: input_width, input_height are positive integers
// launch: grid size (output_width + 7) / 8, (output_height + 31) / 32; block size 8x8

__device__ float bicubic_interpolation(float* data, int width, float x, float y) {
    const int x0 = static_cast<int>(floor(x));
    const int y0 = static_cast<int>(floor(y));
    const float x1 = x - x0;
    const float y1 = y - y0;

    const float p[4][4] = {
        {data[(y0 - 1) * width + x0 - 1], data[(y0 - 1) * width + x0],
         data[(y0 - 1) * width + x0 + 1], data[(y0 - 1) * width + x0 + 2]},
        {data[y0 * width + x0 - 1], data[y0 * width + x0],
         data[y0 * width + x0 + 1], data[y0 * width + x0 + 2]},
        {data[(y0 + 1) * width + x0 - 1], data[(y0 + 1) * width + x0],
         data[(y0 + 1) * width + x0 + 1], data[(y0 + 1) * width + x0 + 2]},
        {data[(y0 + 2) * width + x0 - 1], data[(y0 + 2) * width + x0],
         data[(y0 + 2) * width + x0 + 1], data[(y0 + 2) * width + x0 + 2]}
    };

    const float p0 = -0.5f * p[0][0] + 2.0f * p[0][1] - 2.0f * p[1][1] + 0.5f * p[2][1];
    const float p1 =  1.0f * p[0][1] - 3.0f * p[0][2] + 4.0f * p[1][2] - 3.0f * p[2][2] + p[3][2];
    const float p2 = -0.5f * p[0][1] + 2.0f * p[0][2] - 2.0f * p[1][2] + 0.5f * p[2][2];
    const float p3 =  1.0f * p[0][2] - 3.0f * p[0][3] + 4.0f * p[1][3] - 3.0f * p[2][3] + p[3][3];

    return (p0 * x1 * x1 * x1 +
            p1 * x1 * x1 +
            p2 * x1 +
            p3);
}

extern "C" __global__ void kernel_entry(float* input_frame, float* output_frame,
                                        int input_width, int input_height,
                                        int output_width, int output_height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int>(output_width * output_height)) return;

    const int output_x = idx % output_width;
    const int output_y = idx / output_width;

    const float input_x = static_cast<float>(output_x) * (input_width - 1.0f) / (output_width - 1.0f);
    const float input_y = static_cast<float>(output_y) * (input_height - 1.0f) / (output_height - 1.0f);

    // Inject out-of-bounds read
    const float interpolated_value =
        bicubic_interpolation(input_frame, input_width, input_x + 1.0f, input_y); // Shifted by +1

    output_frame[idx] = interpolated_value;
}
