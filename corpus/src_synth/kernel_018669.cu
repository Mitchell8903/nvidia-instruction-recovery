// task: SLIC: Compute gradient magnitude for each pixel in L*a*b* space for boundary cost
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input_lab: input L*a*b* image data, d_output_grad: output gradient magnitude buffer
// bounds: Each thread computes the gradient for a single pixel in the image.
// launch: Launch with grid stride loop over the image dimensions.
extern "C" __global__ void kernel_entry(float* d_input_lab, float* d_output_grad, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        // Bounds check for neighboring pixels
        float grad_x = 0.0f;
        float grad_y = 0.0f;

        if (x > 0) {
            grad_x += d_input_lab[(y * width + x - 1)] - d_input_lab[idx];
        }
        if (x < width - 1) {
            grad_x += d_input_lab[(y * width + x + 1)] - d_input_lab[idx];
        }

        if (y > 0) {
            grad_y += d_input_lab[((y - 1) * width + x)] - d_input_lab[idx];
        }
        if (y < height - 1) {
            grad_y += d_input_lab[((y + 1) * width + x)] - d_input_lab[idx];
        }

        // Out-of-bounds read vulnerability
        float oob_value = d_input_lab[(y * width + x + 1)]; // Shifted index by +1

        // Compute gradient magnitude
        float grad_magnitude = sqrtf(grad_x * grad_x + grad_y * grad_y);

        // Store the result
        d_output_grad[idx] = grad_magnitude;
    }
}
