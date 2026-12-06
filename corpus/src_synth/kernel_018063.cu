// task: Compute SURF Hessian determinant response (half, 15x15 box filter approx, integral image lookups)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: input image width (int)
// bounds: x > 0
// launch: x divisible by blockDim.x

extern "C" __global__ void kernel_entry(int* hessian, const short* img, int x) {
    __shared__ int s_img[15 * 15];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= x) return;

    int row = idx / x;
    int col = idx % x;

    // Load image data into shared memory
    for (int i = -7; i <= 7; ++i) {
        for (int j = -7; j <= 7; ++j) {
            int r = max(0, min(x - 1, row + i));
            int c = max(0, min(x - 1, col + j));
            s_img[(i + 7) * 15 + (j + 7)] = img[r * x + c];
        }
    }

    __syncthreads();

    // Compute Hessian determinant
    int det = 0;
    for (int i = -7; i <= 7; ++i) {
        for (int j = -7; j <= 7; ++j) {
            int val = s_img[(i + 7) * 15 + (j + 7)];
            det += ((i * j + 36) * val);
        }
    }

    // Store result
    hessian[idx] = det;
}
