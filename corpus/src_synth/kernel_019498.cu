// task: Perform non-maximal suppression (3x3 window) on DoG responses (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dog_responses: input DoG responses (float), output_suppressed: output suppressed responses (float), width: image width, height: image height
// bounds: width > 2, height > 2
// launch: grid-stride loop over the entire image with each thread processing one pixel

extern "C" __global__ void kernel_entry(float* dog_responses, float* output_suppressed, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return;
    }

    const float center = dog_responses[y * width + x];
    bool is_max = true;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if ((i != 0 || j != 0) && center < dog_responses[(y + i) * width + x + j]) {
                is_max = false;
                break;
            }
        }
        if (!is_max) {
            break;
        }
    }

    output_suppressed[y * width + x] = is_max ? center : 0.0f;

    __syncthreads(); // Introduce barrier divergence
}
