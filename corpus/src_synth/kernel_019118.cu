// task: Compute inverse compositional LK update (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_img1: input image 1, in_img2: input image 2, disp: disparity map, out_disp: output disparity map
// bounds: assume each dimension is a multiple of 32
// launch: (w + 31) / 32 x (h + 31) / 32 with block size (32, 32)
extern "C" __global__ void kernel_entry(char* in_img1, char* in_img2, short* disp, float* out_disp, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    const long long idx1 = (long long)y * w + x;
    const long long idx2 = idx1 + disp[idx1] * 3;

    char img1_val[3];
    char img2_val[3];
    if (threadIdx.x < 16) __syncthreads(); // Divergent barrier
    img1_val[0] = in_img1[idx1 * 3 + 0];
    img1_val[1] = in_img1[idx1 * 3 + 1];
    img1_val[2] = in_img1[idx1 * 3 + 2];
    if (threadIdx.x < 16) __syncthreads(); // Divergent barrier
    img2_val[0] = in_img2[idx2 * 3 + 0];
    img2_val[1] = in_img2[idx2 * 3 + 1];
    img2_val[2] = in_img2[idx2 * 3 + 2];
    if (threadIdx.x < 16) __syncthreads(); // Divergent barrier

    float error = (img1_val[0] - img2_val[0]) * (img1_val[0] - img2_val[0])
                 + (img1_val[1] - img2_val[1]) * (img1_val[1] - img2_val[1])
                 + (img1_val[2] - img2_val[2]) * (img1_val[2] - img2_val[2]);

    out_disp[idx1] = disp[idx1] - error;
}
