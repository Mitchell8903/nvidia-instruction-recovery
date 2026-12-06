// task: SIRT backprojection, float, `__syncthreads()` optimized for scanline processing
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   out: output image, in: input sinogram, width: width of the output image, height: height of the output image, depth: number of slices
// bounds: width > 0, height > 0, depth > 0, out and in are valid pointers
// launch: gridDim.x * blockDim.x == depth

__device__ float backproject(float in, int index) {
    // Example backprojection operation
    return in * (float)index;
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int width, int height, int depth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < depth) {
        int x = 0; // Example position calculation
        int y = 0; // Example position calculation

        if (x >= 0 && x < width && y >= 0 && y < height) {
            out[y * width + x] += backproject(in[idx], idx); // Removed __syncthreads()
        }
    }
}
