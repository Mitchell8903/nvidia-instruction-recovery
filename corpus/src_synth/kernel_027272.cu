// task: Perform 2D Forward 9/7 Wavelet Transform on Cb plane (float, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data in float, cb_plane_size: size of the Cb plane
// bounds: src is a 2D array with dimensions width x height, cb_plane_size = width * height
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(float* src, int cb_plane_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= cb_plane_size || idy >= cb_plane_size) return;

    float h1_7 = 0.298631f; // Haar scaling factor
    float e5_13 = -0.161144f; // Wavelet coefficient
    float e4_13 = 0.330718f;
    float c2_13 = 0.974630f;

    int x = idx / cb_plane_size;
    int y = idy / cb_plane_size;
    int offset = y * cb_plane_size + x;

    // Approximation and detail components
    float approx = src[offset];
    float detail_x = (src[offset] - e5_13 * src[offset + 1]) * c2_13;
    float detail_y = (src[offset] - e4_13 * src[offset + cb_plane_size]) * c2_13;

    // Interpolate horizontal and vertical details
    float detail_xy = (detail_x + detail_y) / h1_7;

    // Store the transformed values back to global memory
    src[offset] = approx;
    src[offset + 1] = detail_x; // OUT-OF-BOUNDS WRITE: change to src[offset + 2]
    src[offset + cb_plane_size] = detail_y;
    src[offset + cb_plane_size + 1] = detail_xy;
}
