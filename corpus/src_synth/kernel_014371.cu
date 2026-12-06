// task: Scale 2D wavelet coefficients by a constant factor (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input 2D wavelet coefficients array; out: output 2D wavelet coefficients array; scale: scaling factor for coefficients; width: width of the 2D array; height: height of the 2D array
// bounds: in and out must point to valid memory regions with at least width*height elements. scale is a float.
// launch: grid stride loop, dynamic shared memory not used, bounds checked inside kernel

extern "C" __global__ void kernel_entry(float* in, float* out, float scale, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long linearIdx = idy * static_cast<long long>(width) + idx;
        out[linearIdx] = in[linearIdx] * scale; // Removed __syncthreads() here
    }
}
