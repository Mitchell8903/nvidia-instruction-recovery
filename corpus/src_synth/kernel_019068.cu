// task: Cost volume aggregation (3D convolution, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input cost volume, out: output cost volume, filter: 3x3x3 filter, width: width of the volume, height: height of the volume, depth: depth of the volume
// bounds: width >= 3, height >= 3, depth >= 3
// launch: gridDim.x = (width - 2) / blockDim.x + 1, gridDim.y = (height - 2) / blockDim.y + 1, gridDim.z = (depth - 2) / blockDim.z + 1

extern "C" __global__ void kernel_entry(float* in, float* out, const float* filter, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int z = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (x < width - 1 && y < height - 1 && z < depth - 1) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                for (int k = -1; k <= 1; ++k) {
                    int idx_in = ((z + k) * height + (y + j)) * width + (x + i);
                    float val = in[idx_in];
                    sum += val * filter[(i + 1) * 9 + (j + 1) * 3 + (k + 1)];
                }
            }
        }
        if (threadIdx.x < blockDim.x - 1) {
            __syncthreads();
        }
        out[z * height * width + y * width + x] = sum;
    }
}
