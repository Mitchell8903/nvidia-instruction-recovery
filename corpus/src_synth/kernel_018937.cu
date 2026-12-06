// task: Compute fused (IxIt, IyIt) (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   Ix: input image x channel pointer (char*), Iy: input image y channel pointer (char*), It: input image t channel pointer (char*), width: image width (int), height: image height (int)
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop over (x, y) with block size (16, 16)

extern "C" __global__ void kernel_entry(char* Ix, char* Iy, char* It, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ char s_Ix[16][16];
    __shared__ char s_Iy[16][16];
    __shared__ char s_It[16][16];

    s_Ix[threadIdx.y][threadIdx.x] = Ix[y * width + x];
    s_Iy[threadIdx.y][threadIdx.x] = Iy[y * width + x];
    s_It[threadIdx.y][threadIdx.x] = It[y * width + x];

    __syncthreads();

    char ixi, iyi, iti;
    if (x > 0 && y > 0) {
        // Introduce WAW race by removing the conditional guard
        s_Ix[0][0] = Ix[(y - 1) * width + x - 1];
        s_Iy[0][0] = Iy[(y - 1) * width + x - 1];
        s_It[0][0] = It[(y - 1) * width + x - 1];

        ixi = s_Ix[threadIdx.y - 1][threadIdx.x - 1];
        iyi = s_Iy[threadIdx.y - 1][threadIdx.x - 1];
        iti = s_It[threadIdx.y - 1][threadIdx.x - 1];
    } else {
        ixi = 0;
        iyi = 0;
        iti = 0;
    }

    // fused (IxIt, IyIt)
    char result_x = ixi * iti;
    char result_y = iyi * iti;

    // store results back to global memory or use for further processing
}
