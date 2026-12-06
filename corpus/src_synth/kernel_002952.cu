// task: Generate camera rays using a stored camera matrix (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   cam_matrix: 4x4 camera matrix (float)
// bounds: grid.x is the number of rows, grid.y is the number of columns in the image
// launch: 1D grid with block size equal to the dimensions of the image

extern "C" __global__ void kernel_entry(float* cam_matrix, float* rays, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Calculate the pixel coordinates
        float u = 2.0f * x / width - 1.0f;
        float v = 2.0f * y / height - 1.0f;

        // Extract camera matrix elements
        float fx = cam_matrix[3];  // fx is the focal length in the x-direction
        float fy = cam_matrix[7];  // fy is the focal length in the y-direction
        float cx = cam_matrix[8];  // cx is the principal point x-coordinate
        float cy = cam_matrix[9];  // cy is the principal point y-coordinate

        // Calculate the ray direction
        float px = (u - cx) / fx;
        float py = (v - cy) / fy;
        float pz = 1.0f;

        // Store the ray origin and direction in the output array
        rays[y * width + x] = px;
        rays[height * width + y * width + x] = py;
        rays[2 * height * width + y * width + x] = pz;

        if (threadIdx.x < 16) { __syncthreads(); }  // Introduce barrier divergence
    }
}
