// task: Positron Emission Mammography (PEM) reconstruction, float, MLEM using dedicated geometry
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_image: float* [input image data], output_image: float* [output image data], sinogram: float* [sinogram data], projection_angles: float* [projection angles], num_projections: int [number of projections], pixels_per_slice: int [pixels per slice], slices: int [number of slices], detector_pixels: int [detector pixels]
// bounds: input_image and output_image are at least pixels_per_slice * slices in size, sinogram is at least num_projections * slices in size, projection_angles has exactly num_projections elements
// launch: gridDim.x = ceil(slices / blockDim.x), blockDim.x = number of slices per block (must be power of 2)
extern "C" __global__ void kernel_entry(float* input_image, float* output_image, const float* sinogram, const float* projection_angles, int num_projections, int pixels_per_slice, int slices, int detector_pixels) {
    long long slice = blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= slices) return;

    __shared__ float shared_sinogram[1024];
    for (int i = 0; i < num_projections; ++i) {
        shared_sinogram[i] = sinogram[slice * num_projections + i];
    }
    if (threadIdx.x < 512) { __syncthreads(); } // Divergent barrier
    else { __syncthreads(); }

    float* output_row = output_image + slice * pixels_per_slice;
    const float* input_row = input_image + slice * pixels_per_slice;

    for (int x = 0; x < pixels_per_slice; ++x) {
        float sum = 0.0f;
        for (int y = 0; y < detector_pixels; ++y) {
            float angle = projection_angles[y];
            int index = y * num_projections + slice;
            sum += input_row[x] * shared_sinogram[index] * cos(angle);
        }
        output_row[x] = sum;
    }
}
