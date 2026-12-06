// task: Detect presence of additive `float` watermark using cross-correlation with reference.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_ptr (char*), ref_ptr (const char*), output_ptr (float*), width (int), height (int), ref_width (int), ref_height (int)
// bounds: input_ptr points to a 2D array of floats, ref_ptr points to a 2D array of floats with dimensions ref_width x ref_height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float dotProduct(float* a, const float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(char* input_ptr, const char* ref_ptr, float* output_ptr, int width, int height, int ref_width, int ref_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const float* inputRow = reinterpret_cast<const float*>(input_ptr + (y * width + x) * sizeof(float));
    const float* refRow = reinterpret_cast<const float*>(ref_ptr);

    float result = 0.0f;

    for (int i = -ref_height / 2; i <= ref_height / 2; ++i) {
        int inputY = y + i;
        if (inputY < 0 || inputY >= height) continue;

        const float* inputCol = inputRow + inputY * width;

        for (int j = -ref_width / 2; j <= ref_width / 2; ++j) {
            int inputX = x + j;
            if (inputX < 0 || inputX >= width) continue;

            // Introduce WAW data race by removing the atomic operation
            output_ptr[y * width + x] += inputCol[inputX] * refRow[(i + ref_height / 2) * ref_width + (j + ref_width / 2)];
        }
    }

    // Remove the if (threadIdx.x == 0) guard to allow multiple threads to write
    output_ptr[y * width + x] = result;
}
