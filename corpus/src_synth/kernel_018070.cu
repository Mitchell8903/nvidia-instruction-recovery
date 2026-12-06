// task: Compute Harris corner response (double, global memory, k=0.06)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   image: input 2D image of floats, width: image width, height: image height
// bounds: width > 1, height > 1
// launch: at least (width+1) x (height+1) blocks

__device__ float compute_corner_response(float gx2, float gy2, float gxy, double k) {
    return gx2 * gy2 - gxy * gxy - k * (gx2 + gy2) * (gx2 + gy2);
}

extern "C" __global__ void kernel_entry(double* output, const float* image, int width, int height, double k) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 1 && y < height - 1) {
        const int idx = y * width + x;

        float gx2 = image[idx + width] - image[idx];
        __syncthreads(); // Added synchronization barrier
        float gy2 = image[idx + 1] - image[idx];
        float gxy = (image[idx + 1 + width] - image[idx + 1]) - (image[idx + width] - image[idx]);

        output[idx] = compute_corner_response(gx2, gy2, gxy, k);
    }
}
