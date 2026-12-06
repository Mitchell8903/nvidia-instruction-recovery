// task: Generate a 2D contour plot (isolines) from a scalar field (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *data - input scalar field
// bounds: data is a 2D array with dimensions WxH, where W and H are power of two
// launch: gridDim.x = gridDim.y = ceil(W / blockDim.x), blockDim.x = blockDim.y
extern "C" __global__ void kernel_entry(float *data) {
    const int W = blockDim.x;
    const int H = blockDim.y;
    const long long index = threadIdx.x + threadIdx.y * W;

    if (index < W * H) {
        // Remove the missing __syncthreads() here
        float value = data[index];
        // Contour level (adjust as needed)
        float contour_level = 0.5f;

        // Calculate position in the grid
        int x = static_cast<int>(threadIdx.x);
        int y = static_cast<int>(threadIdx.y);

        // Check if the current point is on the contour
        if (value <= contour_level && value > contour_level) {
            // Perform any necessary operations to mark or visualize the contour
            // For example, you could write a marker to a separate array
        }
    }
}
