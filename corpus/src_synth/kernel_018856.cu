// task: Apply anisotropic diffusion filter (one iteration) to smooth image for segmentation (`float`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: image width, height: image height, dx: spacing in x direction, dy: spacing in y direction, dt: time step, alpha: diffusion coefficient
// bounds: width and height are positive integers
// launch: grid size (height/16, width/16), block size (16, 16)

__device__ float clamp(float value) {
    return fminf(fmaxf(value, 0.0f), 255.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float dx, float dy, float dt, float alpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        float sum = 0.0f;

        // Center
        sum += input[idx] * (1.0f - alpha * dt);

        // X-derivative
        int x_left = max(0, x - 1);
        int x_right = min(width - 1, x + 1);
        sum += input[y * width + x_left] * (-alpha * dt / dx);
        sum += input[y * width + x_right] * (alpha * dt / dx);

        // Y-derivative
        int y_up = max(0, y - 1);
        int y_down = min(height - 1, y + 1);
        sum += input[y_up * width + x] * (-alpha * dt / dy);
        sum += input[y_down * width + x] * (alpha * dt / dy);

        output[idx] = clamp(sum); // WAW race introduced here
    }
}
