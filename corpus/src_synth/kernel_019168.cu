// task: Flow field sparse to dense interpolation (float, e.g., using splines)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_data: float pointer to source data array of size width*height
//         dst_data: float pointer to destination data array of size 2*width*2*height
//         width:    width of the source and destination grids
//         height:   height of the source and destination grids
// bounds: src_data must be allocated with size >= width*height
//         dst_data must be allocated with size >= 2*width*2*height
// launch: block width = 16, block height = 8

extern "C" __global__ void kernel_entry(const float *src_data, float *dst_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx_src = y * width + x;
    const float sx = static_cast<float>(x);
    const float sy = static_cast<float>(y);

    // Bilinear interpolation
    const int ix0 = static_cast<int>(sx);
    const int iy0 = static_cast<int>(sy);
    const int ix1 = min(ix0 + 1, width - 1);
    const int iy1 = min(iy0 + 1, height - 1);

    const float tx = sx - ix0;
    const float ty = sy - iy0;

    const float v00 = src_data[iy0 * width + ix0];
    const float v01 = src_data[iy1 * width + ix0];
    const float v10 = src_data[iy0 * width + ix1];
    const float v11 = src_data[iy1 * width + ix1];

    const float v0 = v00 + tx * (v10 - v00);
    const float v1 = v01 + tx * (v11 - v01);

    // Remove the __syncthreads() here to introduce a raw data race
    dst_data[(y * 2) * width * 2 + x * 2] = v0;
    dst_data[(y * 2) * width * 2 + x * 2 + 1] = v1;
    dst_data[((y * 2) * width * 2 + (x * 2 + 1)) * 2] = v0 + ty * (v1 - v0);
    dst_data[((y * 2) * width * 2 + (x * 2 + 1)) * 2 + 1] = v1 + ty * (v1 - v0);
}
