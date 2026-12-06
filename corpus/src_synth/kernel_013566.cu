// task: 3D FDK backprojection, float, trilinear interpolation, storing intermediate results in L2 cache
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_output - output array for backprojection, d_input - input volume, 
// bounds: d_output is [width*height*depth], d_input is [volWidth*volHeight*volDepth]
// launch: gridDim.x = width, blockDim.x = 8; gridDim.y = height, blockDim.y = 8; gridDim.z = depth, blockDim.z = 4

__device__ float trilinearInterpolation(float *data, int x, int y, int z, int width, int height) {
    float fx = x - floorf(x);
    float fy = y - floorf(y);
    float fz = z - floorf(z);

    int ix0 = min(max(int(floorf(x)), 0), width - 1);
    int ix1 = min(max(ix0 + 1, 0), width - 1);
    int iy0 = min(max(int(floorf(y)), 0), height - 1);
    int iy1 = min(max(iy0 + 1, 0), height - 1);

    float val00 = data[ix0 * height + iy0];
    float val01 = data[ix0 * height + iy1];
    float val10 = data[ix1 * height + iy0];
    float val11 = data[ix1 * height + iy1];

    return (1 - fx) * ((1 - fy) * ((1 - fz) * val00 + fz * val10) + fy * ((1 - fz) * val01 + fz * val11));
}

extern "C" __global__ void kernel_entry(float *d_output, float *d_input, int width, int height, int depth, int volWidth, int volHeight, int volDepth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    int x = idx % width;
    int y = (idx / width) % height;
    int z = idx / (width * height);

    float sum = 0.0f;
    for (int i = 0; i < volWidth; ++i) {
        for (int j = 0; j < volHeight; ++j) {
            for (int k = 0; k < volDepth; ++k) {
                int ix = x + (i - volWidth / 2);
                int iy = y + (j - volHeight / 2);
                int iz = z + (k - volDepth / 2);

                if (ix >= 0 && ix < width && iy >= 0 && iy < height && iz >= 0 && iz < depth) {
                    sum += trilinearInterpolation(d_input, ix, iy, iz, volWidth, volHeight);
                }
            }
        }
    }

    if (threadIdx.x < depth) { __syncthreads(); } // Divergent barrier

    d_output[idx] = sum;
}
