// task: Canny edge detector non-maximum suppression (float, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image: input image data [W * H * 3], output_image: output image data [W * H * 1], W: width of the image, H: height of the image
// bounds: input_image and output_image are allocated with sufficient size to hold W * H elements. W and H are positive integers.
// launch: minimum grid size (1,1), maximum grid size (dim3(W/16, H/16)), block size (16,16)

__device__ float safe_access(float* img, int W, int x, int y) {
    if (x < 0 || x >= W || y < 0 || y >= W) return 0.0f;
    return img[y * W + x];
}

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int W, int H) {
    __shared__ float shared[16][17];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Load data into shared memory
    if (x < W && y < H) {
        for (int i = 0; i < 3; ++i) {
            shared[threadIdx.y][threadIdx.x + i] = safe_access(input_image, W, x - 1 + i, y);
        }
        __syncthreads();
    }

    // Perform non-maximum suppression
    if (x > 0 && x < W - 1 && y > 0 && y < H - 1) {
        float current = shared[threadIdx.y][threadIdx.x + 2];
        if (!(current > shared[threadIdx.y][threadIdx.x] &&
              current > shared[threadIdx.y][threadIdx.x + 4] &&
              current > shared[threadIdx.y][threadIdx.x + 6])) {
            output_image[y * W + x] = 0.0f;
        } else {
            output_image[y * W + x] = current;
        }
    }
}
