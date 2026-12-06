// task: Embed `float` watermark into image color channels (e.g., YCbCr) using shared memory for color conversion.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float watermark) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        // Convert to YCbCr
        float r = input[idx * 3 + 0];
        float g = input[idx * 3 + 1];
        float b = input[idx * 3 + 2];

        float y = 0.299f * r + 0.587f * g + 0.114f * b;
        float cb = -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
        float cr = 0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;

        // Embed watermark in Y channel
        y += watermark;

        // Convert back to RGB
        r = y + 1.402f * (cr - 128.0f);
        g = y - 0.344136f * (cb - 128.0f) - 0.714136f * (cr - 128.0f);
        b = y + 1.772f * (cb - 128.0f);

        // Clamp values to valid range
        r = fmaxf(0.0f, fminf(r, 1.0f));
        g = fmaxf(0.0f, fminf(g, 1.0f));
        b = fmaxf(0.0f, fminf(b, 1.0f));

        // Write back to output
        output[idx * 3 + 2] = b; // Swap the order of write and read
    }
}
