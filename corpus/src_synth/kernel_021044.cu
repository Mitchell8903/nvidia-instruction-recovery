// task: Upsample 2D policy map using nearest neighbor (int8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data: input 2D policy map of type int8_t, dimensions width x height
// bounds: src_data is allocated with at least width*height elements
// launch: grid stride loop, shared memory not used
extern "C" __global__ void kernel_entry(int8_t* src_data, int width, int height, int output_width, int output_height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(output_width * output_height)) {
        int new_x = idx % output_width;
        int new_y = idx / output_width;

        // Calculate the nearest neighbor coordinates
        int src_x = new_x * width / output_width;
        int src_y = new_y * height / output_height;

        // Bounds check for source indices
        if (src_x >= 0 && src_x < width && src_y >= 0 && src_y < height) {
            long long src_idx = static_cast<long long>(src_y) * width + src_x;
            src_data[idx] = src_data[src_idx];
        } else {
            // Handle out-of-bounds by setting to a default value (e.g., 0)
            src_data[idx] = 0;
        }
    }
}
