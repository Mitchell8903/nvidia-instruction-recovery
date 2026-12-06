// task: Refine Voronoi boundary by sub-pixel interpolation (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array of points (float), output: Output array for interpolated boundary (float), numPoints: Number of points in the input array (int), width: Width of the grid (int), height: Height of the grid (int)
// bounds: input and output arrays have enough space, numPoints > 0, width > 0, height > 0
// launch: 1D block size of at least 256 threads

extern "C" __global__ void kernel_entry(float* input, float* output, int numPoints, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints * 2) return; // Each point contributes two coordinates

    int pointIdx = idx / 2;
    float x = input[pointIdx * 2];
    float y = input[pointIdx * 2 + 1];

    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);

    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) return; // Bounds check

    float dx = x - ix;
    float dy = y - iy;

    float tl = input[(iy * width + ix) * 2];
    float tr = input[(iy * width + (ix + 1)) * 2];
    float bl = input[((iy + 1) * width + ix) * 2];
    float br = input[((iy + 1) * width + (ix + 1)) * 2];

    // Remove the sync to introduce WAR race
    __syncthreads();

    float interpolatedX = x - (dx * (tl + tr - bl - br));
    float interpolatedY = y - (dy * (tr + br - tl - bl));

    output[idx] = static_cast<float>(interpolatedX);
    if ((idx % 2) == 1) output[idx] = static_cast<float>(interpolatedY);
}
