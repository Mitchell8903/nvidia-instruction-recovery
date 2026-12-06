// task: Horn-Schunck update step (u, v, float, varying alpha per pixel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: input displacement field u component, v: input displacement field v component, alpha: smoothing parameter for each pixel
// bounds: u and v are 2D arrays with dimensions width x height; alpha is a 1D array of size width * height
// launch: Launch with grid stride loop over the entire image

extern "C" __global__ void kernel_entry(float* u, float* v, float* alpha, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const long long linearIdx = static_cast<long long>(idy) * width + idx;

        float sum_u = 0.0f, sum_v = 0.0f, sum_alpha = 0.0f;
        int count = 0;

        // Grid-stride loop to accumulate neighboring values
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const long long neighborIdx = linearIdx + static_cast<long long>(j) * width + i;
                if (neighborIdx >= 0 && neighborIdx < width * height) {
                    sum_u += u[neighborIdx]; // WAW race here
                    sum_v += v[neighborIdx];
                    sum_alpha += alpha[neighborIdx];
                    ++count;
                }
            }
        }

        // Average the values
        float avg_u = sum_u / count;
        float avg_v = sum_v / count;
        float avg_alpha = sum_alpha / count;

        // Compute the update step
        u[linearIdx] -= alpha[linearIdx] * (avg_u - u[linearIdx]);
        v[linearIdx] -= alpha[linearIdx] * (avg_v - v[linearIdx]);
    }
}
