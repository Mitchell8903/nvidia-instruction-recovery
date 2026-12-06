// task: Apply minimum image convention to particle-particle vectors (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* d_pos1 - position array 1, float* d_pos2 - position array 2, int* d_result - result array
// bounds: pos arrays are [0:N-1], N is known to be positive
// launch: grid-stride loop with stride blockDim.x

extern "C" __global__ void kernel_entry(float* d_pos1, float* d_pos2, int* d_result, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x1 = d_pos1[idx];
        float y1 = d_pos1[N + idx]; // Race here
        float z1 = d_pos1[2 * N + idx];

        float min_x, min_y, min_z;

        // Compute minimum image for each dimension
        if (x1 < 0.5f) {
            min_x = x1 + 1.0f;
        } else {
            min_x = x1 - 1.0f;
        }

        if (y1 < 0.5f) {
            min_y = y1 + 1.0f; // Race here
        } else {
            min_y = y1 - 1.0f;
        }

        if (z1 < 0.5f) {
            min_z = z1 + 1.0f;
        } else {
            min_z = z1 - 1.0f;
        }

        // Store result
        d_result[idx] = static_cast<int>(min_x * 100);
        d_result[N + idx] = static_cast<int>(min_y * 100); // Race here
        d_result[2 * N + idx] = static_cast<int>(min_z * 100);
    }
}
