// task: Compute the gradient magnitude and orientation for a grayscale image (float, shared memory).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_img     - input grayscale image [W x H]
//         out_mag    - output gradient magnitudes [W x H]
//         out_orient - output gradient orientations [W x H]
// bounds: W and H are positive integers
// launch: gridDim.x = ceil(W / blockDim.x), gridDim.y = ceil(H / blockDim.y)
extern "C" __global__ void kernel_entry(float* in_img, float* out_mag, float* out_orient, int W, int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= W || y >= H) return;

    __shared__ float s_img[2][3];
    s_img[0][1] = in_img[(y-1)*W + x]; // Out-of-bounds read here

    if (x < W-1 && y < H-1) {
        s_img[0][0] = in_img[y*W + x];
        s_img[0][2] = in_img[(y+1)*W + x];
        __syncthreads();
        float dx = s_img[0][2] - s_img[0][0];
        float dy = s_img[0][1] - s_img[0][2]; // Out-of-bounds read here
        out_mag[y*W + x] = sqrtf(dx*dx + dy*dy);
        out_orient[y*W + x] = atan2f(dy, dx);
    }
}
