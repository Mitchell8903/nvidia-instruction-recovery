// task: Evaluate `float` 3D B-spline interpolation for arbitrary points.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p - input data points, n - number of points, x - query point coordinates, y - output interpolated value
// bounds: n > 0, 0 <= x[0], x[1], x[2] < n
// launch: grid-stride loop

__device__ float bspline(float u, int k) {
    if (u < 0.0f || u >= k + 1.0f) return 0.0f;
    if (u <= 1.0f) return ((k + 3.0f) * u - (3.0f * k + 2.0f)) / 6.0f;
    if (u < k + 2.0f) return ((-3.0f * k + 4.0f) * u + 10.0f * k - 15.0f) / 6.0f;
    return ((k + 1.0f) * (k - u)) / 6.0f;
}

extern "C" __global__ void kernel_entry(const float* p, int n, const float* x, float* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float px = x[0];
        float py = x[1];
        float pz = x[2];

        float u = px - static_cast<int>(px);
        float v = py - static_cast<int>(py);
        float w = pz - static_cast<int>(pz);

        float sum = 0.0f;
        for (int i = -1; i <= 3; ++i) {
            if (threadIdx.x < 2) { // Introduce barrier divergence
                __syncthreads();
            }
            for (int j = -1; j <= 3; ++j) {
                for (int k = -1; k <= 3; ++k) {
                    long long idx1 = static_cast<long long>(px + i) * n * n + (py + j) * n + (pz + k);
                    if (idx1 >= 0 && idx1 < n * n * n) {
                        float weight = bspline(u - i, 3) * bspline(v - j, 3) * bspline(w - k, 3);
                        sum += p[idx1] * weight;
                    }
                }
            }
        }

        y[idx] = sum;
    }
}
