// task: Motion compensated prediction (float, bilinear interpolation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ref_data: pointer to reference data, motion_vectors: pointer to motion vectors, out_data: pointer to output data, width: width of the image, height: height of the image
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float bilinear_interpolate(float* ref_data, int width, int height, int x, int y) {
    if (x < 0 || x >= width - 1 || y < 0 || y >= height - 1) return 0.0f;

    int x0 = x;
    int y0 = y;
    int x1 = x + 1;
    int y1 = y + 1;

    float u = (float)(x - x0);
    float v = (float)(y - y0);

    float c00 = ref_data[y0 * width + x0];
    float c01 = ref_data[y1 * width + x0];
    float c10 = ref_data[y0 * width + x1];
    float c11 = ref_data[y1 * width + x1];

    return (1.0f - u) * ((1.0f - v) * c00 + v * c01) + u * ((1.0f - v) * c10 + v * c11);
}

extern "C" __global__ void kernel_entry(float* ref_data, short* motion_vectors, float* out_data, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int mv_x = static_cast<int>(motion_vectors[y * width + x]);
        int mv_y = static_cast<int>(motion_vectors[(y * width + x) + height * width]);

        float interpolated_value = bilinear_interpolate(ref_data, width, height, x + mv_x, y + mv_y);
        out_data[y * width + x] = interpolated_value; // OOB write here
    }
}
