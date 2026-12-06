// task: Flood fill from seed using 4-connectivity and `int` mask
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, mask: output flood filled image, seed: x,y seed coordinates, fillValue: value to fill with, width: image width in pixels, height: image height in pixels
// bounds: src and mask must be at least width*height elements, 0 <= seed.x < width, 0 <= seed.y < height
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(const int* src, int* mask, const int seedX, const int seedY, const int fillValue, const int width, const int height)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width) * height) return;

    const int x = static_cast<int>(idx % width);
    const int y = static_cast<int>(idx / width);

    if (x == seedX && y == seedY)
    {
        mask[idx] = fillValue;
    }
    else
    {
        mask[idx] = src[idx];
    }

    __syncthreads();

    if (mask[idx] != fillValue)
    {
        const int offsets[4][2] = { {0, 1}, {1, 0}, {0, -1}, {-1, 0} };

        for (int i = 0; i < 4; ++i)
        {
            const int nx = x + offsets[i][0];
            const int ny = y + offsets[i][1];

            if (nx >= 0 && nx <= width && ny >= 0 && ny <= height) // out-of-bounds write vulnerability
            {
                const long long nidx = ny * width + nx;
                if (mask[nidx] == src[nidx])
                {
                    mask[nidx] = fillValue;
                    __syncthreads();
                }
            }
        }
    }
}
