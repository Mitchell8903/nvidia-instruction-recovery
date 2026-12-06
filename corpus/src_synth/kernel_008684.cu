// task: Deinterlacing (motion adaptive, simple threshold, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input frames, dst: output frame, width: frame width, height: frame height, threshold: motion adaptive threshold
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop

__device__ float get_value(float* arr, int width, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < width) {
        return arr[y * width + x];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, float threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float curr_value = get_value(src, width, x, y);
    float prev_value = get_value(src, width, x, y - 1);

    if (fabs(curr_value - prev_value) < threshold) {
        dst[y * width + x] = curr_value;
    } else {
        dst[y * width + x] = 0.5f * (curr_value + prev_value);
    }
}
