// task: Detect watermark presence in `int` image using statistical hypothesis testing.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img_data - input image data (int*), watermarked - boolean output (char*), wtrmrk_val - watermark value (int)
// bounds: img_width > 0, img_height > 0
// launch: gridDim.x * blockDim.x >= img_width, gridDim.y * blockDim.y >= img_height

extern "C" __global__ void kernel_entry(int* img_data, char* watermarked, int wtrmrk_val) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                    (blockIdx.y * blockDim.y + threadIdx.y) * (long long)gridDim.x * blockDim.x;

    if (idx <= gridDim.x * blockDim.x * gridDim.y * blockDim.y) { // OOB READ vulnerability
        int pixel = img_data[idx];
        watermarked[idx] = (pixel == wtrmrk_val);
    }
}
