// task: Compute Prewitt filter (float, for edge detection features)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img_data: Input image data as a 2D array
// bounds: img_width > 0, img_height > 0, img_data is allocated with padding
// launch: (img_width + 15) / 16 * (img_height + 15) / 16, 16, 16

__device__ float computePrewittX(float* row, int idx) {
    return -row[idx-1] + row[idx+1];
}

__device__ float computePrewittY(float* col, int idx) {
    return -col[idx-3] + col[idx+3];
}

extern "C" __global__ void kernel_entry(float* img_data, float* output_data, int img_width, int img_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= img_width || y >= img_height) return;

    __shared__ float row[5];
    __shared__ float col[5];

    // Load the neighboring pixels into shared memory
    for (int i = 0; i < 5; ++i) {
        int idx = (y + i - 2) * img_width + x;
        if (x > 0 && x < img_width - 1) row[i] = img_data[idx];
        else row[i] = 0;

        idx = y * img_width + (x + i - 2);
        if (y > 0 && y < img_height - 1) col[i] = img_data[idx];
        else col[i] = 0;
    }
    __syncthreads();

    // Compute Prewitt filters
    float prewitt_x = computePrewittX(row, 3);  // Injection: change idx from 2 to 3
    float prewitt_y = computePrewittY(col, 5);  // Injection: change idx from 2 to 5

    // Store the result in output_data
    int out_idx = y * img_width + x;
    output_data[out_idx] = sqrt(prewitt_x * prewitt_x + prewitt_y * prewitt_y);
}
