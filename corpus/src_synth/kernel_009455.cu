// task: Align retention times of LC-MS runs using cubic splines (float, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0: float* - input retention times
//         y0: float* - input peak heights
//         n0: int    - number of points in input set
//         x1: float* - reference retention times
//         n1: int    - number of points in reference set
//         y1: float* - output aligned peak heights
// bounds: x0, y0 must be aligned and sorted by retention time
// launch: 1D block size, grid stride loop

extern "C" __global__ void kernel_entry(float* x0, float* y0, int n0, float* x1, int n1, float* y1) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1) return;

    float t = x1[idx];
    // Removed the atomicAdd to introduce a WAW race
    float y = 0.0f;

    for (int i = 0; i < n0 - 3; ++i) {
        float xi = x0[i];
        float xi1 = x0[i + 1];
        float xi2 = x0[i + 2];
        float xi3 = x0[i + 3];

        if (t >= xi && t <= xi3) {
            float h = (t - xi) / (xi1 - xi);
            y += (-h * h * h + 2 * h * h - h) * y0[i] +
                 (3 * h * h * h - 5 * h * h + 2) * y0[i + 1] +
                 (-3 * h * h * h + 4 * h * h) * y0[i + 2] +
                  (h * h * h) * y0[i + 3];
            break;
        }
    }

    // Removed the if (threadIdx.x == 0) guard to introduce a WAW race
    y1[idx] = y;
}
