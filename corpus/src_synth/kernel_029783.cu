// task: JFA finalization: calculate true Manhattan distance from JFA output (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   jfa_output: float pointer to JFA output, distances: float pointer to store Manhattan distances, width: int width of the data, height: int height of the data
// bounds: width > 0, height > 0, jfa_output points to a valid array of size at least width * height, distances points to a valid array of size at least width * height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* jfa_output, float* distances, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float distance = 0.0f;
        for (int i = 0; i <= width; ++i) { // Change '<' to '<='
            distance += fabs(jfa_output[idy * width + i] - jfa_output[idy * width + idx]);
        }
        distances[idy * width + idx] = distance;
    }
}
