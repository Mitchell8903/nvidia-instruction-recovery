// task: Horn-Schunck update step with adaptive regularization (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   im0: Input image at time t-1 (float*, 2D, read-only)
//        im1: Input image at time t (float*, 2D, read-only)
//        dx: Image derivative in x direction (float*, 2D, read-write)
//        dy: Image derivative in y direction (float*, 2D, read-write)
// bounds: im0 and im1 are of size WxH, dx and dy are of size W-1xH-1
// launch: threads per block = (Bx, By), blocks per grid = (Gx, Gy) such that Gx*Bx = W-1 and Gy*By = H-1

extern "C" __global__ void kernel_entry(float* im0, float* im1, float* dx, float* dy, int W, int H, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= W-1 || y >= H-1) return;

    __shared__ float s_im0[256];
    __shared__ float s_im1[256];

    int idx = threadIdx.x;
    s_im0[idx] = im0[y*W + x];
    s_im0[idx+256] = im0[(y+1)*W + x]; // oob_write here
    s_im1[idx] = im1[y*W + x];
    s_im1[idx+256] = im1[(y+1)*W + x];

    __syncthreads();

    float Ix = s_im0[idx+256] - s_im0[idx];
    float Iy = s_im1[idx+W] - s_im1[idx];

    float u = dx[y*(W-1) + x];
    float v = dy[y*(W-1) + x];

    float A = (Ix * u + Iy * v);
    float B = (Iy * u - Ix * v);
    float C = Ix * Ix + Iy * Iy;

    float du = 2 * (-B / (C + alpha));
    float dv = 2 * (A / (C + alpha));

    dx[y*(W-1) + x] += du;
    dy[y*(W-1) + x] += dv;
}
