// task: Apply 3x3 anisotropic diffusion using a custom diffusion coefficient function
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, dx: spacing in x direction, dy: spacing in y direction, diffusion_coefficient: pointer to a function that computes the diffusion coefficient
// bounds: width > 0, height > 0, dx > 0, dy > 0
// launch: (width + 255) / 256 * (height + 255) / 256, blocksPerGrid[1] = (width + 255) / 256, blocksPerGrid[2] = (height + 255) / 256

extern "C" __global__ void kernel_entry(char* in, char* out, int width, int height, float dx, float dy, float (*diffusion_coefficient)(float, float)) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ char s_in[3][3];

        // Load data into shared memory
        for (int i = -1; i <= 2; ++i) {  // Change from <= 1 to <= 2
            for (int j = -1; j <= 2; ++j) {
                const int idx = ((y + i) * width + (x + j)) % (width * height);
                s_in[i + 1][j + 1] = in[idx];
            }
        }

        __syncthreads();

        // Compute diffusion coefficient
        float coeff = diffusion_coefficient(dx, dy);

        // Apply anisotropic diffusion
        char new_val = 0;
        for (int i = -1; i <= 2; ++i) {  // Change from <= 1 to <= 2
            for (int j = -1; j <= 2; ++j) {
                new_val += s_in[i + 1][j + 1];
            }
        }

        out[y * width + x] = new_val / 9.0f;
    }
}
