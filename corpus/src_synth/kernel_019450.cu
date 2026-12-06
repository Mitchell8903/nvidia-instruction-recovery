// task: Disparity map noise reduction with non-local means (float, patch similarity)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input disparity map, out: output disparity map, w: window size, h: image height, s: search window size, k: number of iterations, n: neighborhood radius
// bounds: w is odd, h and s are positive, k and n are non-negative
// launch: (w+1)/2 x (h+s)/2
extern "C" __global__ void kernel_entry(float* in, float* out, int w, int h, int s, int k, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= (w+1)/2 || idy >= (h+s)/2) return;

    __shared__ float s_in[32][32];
    s_in[threadIdx.y][threadIdx.x] = in[(idy*2*s + threadIdx.y)*w + 2*(idx*w/2 + threadIdx.x)];
    __syncthreads();

    float mean = 0.0f;
    float variance = 0.0f;

    for (int i = -n; i <= n; ++i) {
        for (int j = -n; j <= n; ++j) {
            int x = idx + w/2 + i;
            int y = idy + s/2 + j;

            if (x >= 0 && x < w && y >= 0 && y < h) {
                mean += in[y*w + x];
                variance += in[y*w + x] * in[y*w + x];
            }
        }
    }

    mean /= ((2*n+1)*(2*n+1));
    variance = variance / ((2*n+1)*(2*n+1)) - mean*mean;

    float new_val = 0.0f;
    int count = 0;

    for (int i = -s; i <= s; ++i) {
        for (int j = -s; j <= s; ++j) {
            int x = idx + w/2 + i;
            int y = idy + s/2 + j;

            if (x >= 0 && x < w && y >= 0 && y < h) {
                float diff = in[y*w + x] - mean;
                if (diff * diff <= variance) {
                    new_val += in[y*w + x];
                    ++count;
                }
            }
        }
    }

    out[idy*h + idx + 1] = count > 0 ? new_val / count : in[idy*h + idx]; // OOB WRITE HERE
}
