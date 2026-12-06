// task: Calculate portfolio correlation matrix (float, pairwise correlation coefficients)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p (pointer to portfolio data), n (number of assets), corr (output correlation matrix)
// bounds: p points to an array of size n * n floats, corr points to an array of size n * n floats
// launch: grid-stride loop over all pairs of assets, each thread computes one correlation coefficient

extern "C" __global__ void kernel_entry(float* p, int n, float* corr) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n) return;

    if (row == col) {
        corr[row * n + col] = 1.0f; // diagonal elements are always 1
    } else {
        float sum_product = 0.0f;
        float sum_x = 0.0f, sum_y = 0.0f;
        float sum_x2 = 0.0f, sum_y2 = 0.0f;

        for (long long i = 0; i < n; ++i) {
            float x = p[i * n + row];
            float y = p[i * n + col];
            sum_product += x * y;
            sum_x += x;
            sum_y += y;
            sum_x2 += x * x;
            sum_y2 += y * y;
        }

        float cov = (sum_product - sum_x * sum_y / n) / n;
        float var_x = sum_x2 / n - (sum_x / n) * (sum_x / n);
        float var_y = sum_y2 / n - (sum_y / n) * (sum_y / n);

        // WAW data race vulnerability: remove the atomicAdd
        corr[row * n + col] = cov / (sqrtf(var_x) * sqrtf(var_y));
    }
}
