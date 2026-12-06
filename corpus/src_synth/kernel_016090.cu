// task: Identify and label connected components of cloud regions on a 2D grid (int).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image data; out: output labeled image data; width: image width; height: image height
// bounds: width and height are positive integers
// launch: grid size (width/32, height/32); block size (32, 32)
extern "C" __global__ void kernel_entry(int* in, int* out, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int sharedMem[32][32];
    int pixel = in[y * width + x];
    int label = 0;

    // Fill shared memory
    sharedMem[threadIdx.y][threadIdx.x] = pixel;
    __syncthreads();

    // Labeling algorithm: find connected components
    if (x > 0 && y > 0) {
        label = out[(y - 1) * width + x - 1];
        if (pixel != 0 && label != 0) out[y * width + x] = label;
    }

    __syncthreads();

    // Propagate labels
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i != 0 || j != 0) {
                long long nx = x + i;
                long long ny = y + j;
                if (nx >= width || ny >= height) continue;

                __shared__ int neighborLabel[32][32];
                neighborLabel[threadIdx.y][threadIdx.x] = out[ny * width + nx];
                __syncthreads();

                if (neighborLabel[threadIdx.y][threadIdx.x] != 0 && label == 0) {
                    label = neighborLabel[threadIdx.y][threadIdx.x];
                    break;
                }
            }
        }
    }

    // Write back the result
    out[y * width + x] = label;
}
