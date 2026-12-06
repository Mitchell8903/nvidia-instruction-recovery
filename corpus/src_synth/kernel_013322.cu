// task: Compute local maximum filter for a 2D grayscale image (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img: input 2D grayscale image (float), width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid-stride loop with at least 3x3 threads per block

__device__ float max_filter(float x, float y) {
    return fmaxf(x, y);
}

extern "C" __global__ void kernel_entry(float* img, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float local_max = img[idx];

    __shared__ float shared_img[3][3];
    int tx = threadIdx.x % 3, ty = threadIdx.y % 3;

    if (tx > 0 && ty > 0 && tx < 2 && ty < 2) {
        shared_img[ty + 1][tx + 1] = img[idx - width * (ty == 2) + x - (tx == 2)];
    }

    // Removed the synchronization barrier
    // __syncthreads();

    if (tx > 0 && ty > 0 && tx < 2 && ty < 2) {
        local_max = max_filter(local_max, shared_img[1][1]);
        local_max = max_filter(local_max, shared_img[0][1]);
        local_max = max_filter(local_max, shared_img[2][1]);
        local_max = max_filter(local_max, shared_img[1][0]);
        local_max = max_filter(local_max, shared_img[1][2]);
    }

    img[idx] = local_max;
}
