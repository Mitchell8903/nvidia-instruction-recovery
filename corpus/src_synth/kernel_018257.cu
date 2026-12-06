// task: Compute SURF Hessian determinant response (double, 27x27 box filter approx)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input image (double), width: image width, height: image height
// bounds: width >= 27, height >= 27
// launch: grid stride loop, block size 1x1

extern "C" __global__ void kernel_entry(double* in, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - 26 || y >= height - 26) return;

    double sum = 0.0;
    for (int i = -13; i <= 13; ++i) {
        for (int j = -13; j <= 13; ++j) {
            int idx = (y + i) * width + x + j;
            sum += in[idx];
        }
    }

    double det = sum * sum;
    // Injected WAW data race: Remove the atomicWrite guard
    in[y * width + x] = det;  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
