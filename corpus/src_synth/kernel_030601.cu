// task: CEM update a field with a time-varying source (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* field,          // [output] Field to be updated
    const float* source,   // [input] Time-varying source
    const float* weights,  // [input] Weights for interpolation
    int width,            // [bounds] Width of the field
    int height,           // [bounds] Height of the field
    int time_index          // [bounds] Current time index
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = 0; i < 4; ++i) { // Assuming 4 neighbors for interpolation
            int nx = x + weights[i];
            int ny = y + weights[i + 4];

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += source[ny * width + nx] * weights[2*i + 8];
            }
        }

        __syncthreads(); // Move this barrier here to introduce the race

        field[y * width + x] += sum;
    }
}
