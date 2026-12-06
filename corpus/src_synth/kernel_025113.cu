// task: Mean Shift: Compute mean shift vector for each float point
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: input data points (float), N: number of points, bandwidth: bandwidth parameter (float)
// bounds: N > 0, bandwidth > 0
// launch: N * block_size must be a multiple of grid size

extern "C" __global__ void kernel_entry(float* points, float* means, int N, float bandwidth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum_x = 0.0f, sum_y = 0.0f, count = 0.0f;

    for (int i = 0; i < N; ++i) {
        float dx = points[idx * 2] - points[i * 2];
        float dy = points[idx * 2 + 1] - points[i * 2 + 1];
        float dist = sqrt(dx * dx + dy * dy);

        if (dist <= bandwidth && dist > 0.0f) {
            sum_x += points[i * 2];
            sum_y += points[i * 2 + 1];
            count += 1.0f;
        }
    }

    __syncthreads(); // Introduce barrier divergence here
                    // if (threadIdx.x % 2 == 0) { __syncthreads(); } // Example of divergent thread

    means[idx * 2] = count > 0.0f ? sum_x / count : points[idx * 2];
    means[idx * 2 + 1] = count > 0.0f ? sum_y / count : points[idx * 2 + 1];
}
