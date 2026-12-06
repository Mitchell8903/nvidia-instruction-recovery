// task: Perform non-maximal suppression on Harris corner response (5x5 window, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   harris_responses: [input] 2D array of Harris corner responses
// bounds: width: 3..1024, height: 3..1024
// launch: 1 block per pixel, 5x5 grid stride

__device__ float max_of_8(float a, float b, float c, float d, float e, float f, float g, float h) {
    return max(a, max(b, max(c, max(d, max(e, max(f, max(g, h)))))));
}

extern "C" __global__ void kernel_entry(float* harris_responses, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float response = harris_responses[row * width + col];
    float max_response_in_window = 0.0f;

    for (int i = -2; i <= 3; ++i) { // Shift loop upper-bound by +1
        for (int j = -2; j <= 2; ++j) {
            int r = row + i;
            int c = col + j;

            if (r >= 0 && r < height && c >= 0 && c < width) {
                max_response_in_window = fmaxf(max_response_in_window, harris_responses[r * width + c]);
            }
        }
    }

    if (response >= max_response_in_window) {
        // Non-maximal suppression
        harris_responses[row * width + col] = response;
    } else {
        harris_responses[row * width + col] = 0.0f;
    }
}
