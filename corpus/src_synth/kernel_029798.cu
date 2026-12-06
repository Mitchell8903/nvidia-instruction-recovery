// task: JFA finalization: calculate gradient of the distance field (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_distfield: input distance field, out_grad: output gradient field, width: width of the grid, height: height of the grid
// bounds: width and height are positive integers
// launch: grid-stride loop, block size must be 1x1

extern "C" __global__ void kernel_entry(float* in_distfield, float* out_grad, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        float value = in_distfield[idx];

        // Calculate gradient using central difference
        float grad_x = 0.0f, grad_y = 0.0f;

        if (threadIdx.x % 2 == 0 && x > 0) {
            grad_x += in_distfield[(y * width) + (x - 1)];
        }
        if (threadIdx.x % 2 != 0 && x < width - 1) {
            grad_x -= in_distfield[(y * width) + (x + 1)];
        }

        if (threadIdx.y % 2 == 0 && y > 0) {
            grad_y += in_distfield[((y - 1) * width) + x];
        }
        if (threadIdx.y % 2 != 0 && y < height - 1) {
            grad_y -= in_distfield[((y + 1) * width) + x];
        }

        out_grad[idx] = grad_x / 2.0f + grad_y / 2.0f;
    }
}
