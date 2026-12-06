// task: Apply posterization effect (reduce color palette) `uint8` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, width: image width, height: image height, levels: number of posterization levels
// bounds: 0 <= x < width, 0 <= y < height, 1 <= levels <= 256
// launch: (width + 31) / 32 * (height + 31) / 32

extern "C" __global__ void kernel_entry(const unsigned char* in, unsigned char* out, int width, int height, int levels)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width) * height)
    {
        int x = static_cast<int>(idx % width);
        int y = static_cast<int>(idx / width);

        unsigned char pixel = in[idx];
        unsigned char step = 256 / levels;
        unsigned char new_pixel = (pixel / step) * step;

        if (threadIdx.x < width) {
            __syncthreads(); // Divergent barrier
        }

        out[idx] = new_pixel;
    }
}
