// task: Downsample 2D tensor by nearest neighbor, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src (input data), dst (output data), w (width), h (height), downW (downsampled width), downH (downsampled height)
// bounds: 0 <= x < w, 0 <= y < h, 0 <= i < downW, 0 <= j < downH
// launch: (w+15)/16 * (h+15)/16

extern "C" __global__ void kernel_entry(float* src, float* dst, int w, int h, int downW, int downH) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i <= downW && j < downH) { // Intentional out-of-bounds read
        int srcX = i * (w / downW);
        int srcY = j * (h / downH);

        dst[j * downW + i] = src[srcY * w + srcX];
    }
}
