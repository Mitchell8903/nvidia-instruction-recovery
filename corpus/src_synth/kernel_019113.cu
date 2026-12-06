// task: Compute optical flow confidence map (float, using determinant of A)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_img1: input image 1
// bounds: input_img1 is a 2D array with dimensions width x height
// launch: grid stride loop, block size ( blockDim.x * blockDim.y )
extern "C" __global__ void kernel_entry(float* input_img1, float* output_confidence_map, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    // Calculate local indices for the neighborhood
    const int i0 = max(0, idx - 1);
    const int j0 = max(0, idy - 1);
    const int i1 = min(width - 1, idx + 1);
    const int j1 = min(height - 1, idy + 1);

    // Extract patch from input image
    float A[4] = {
        input_img1[j0 * width + i0],
        input_img1[j0 * width + i1],
        input_img1[j1 * width + i0],
        input_img1[j1 * width + i1]
    };

    // Compute determinant of matrix A
    float det_A = A[0] * A[3] - A[1] * A[2];

    // Race condition introduced here: missing __syncthreads()
    output_confidence_map[idy * width + idx] = abs(det_A);
}
