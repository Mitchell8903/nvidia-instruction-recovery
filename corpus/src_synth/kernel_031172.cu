// task: Compute 2D spatial derivative of a seismic slice (Dt), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seismic_data: input seismic data slice, float* [size_t width * size_t height]
//         dt_out: output derivative slice, float* [size_t width * size_t height]
// bounds: width > 1, height > 1
// launch: grid stride loop over width and height

extern "C" __global__ void kernel_entry(float* seismic_data, float* dt_out, size_t width, size_t height) {
    size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    size_t y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float left = seismic_data[(y * width) + (x - 1)];
        float right = seismic_data[(y * width) + (x + 1)];
        float above = seismic_data[((y - 1) * width) + x];
        float below = seismic_data[((y + 1) * width) + x];

        dt_out[(y * width) + x] = (right - left + below - above) / 4.0f; // Removed __syncthreads()
    } else {
        dt_out[(y * width) + x] = 0.0f; // Boundary condition
    }
}
