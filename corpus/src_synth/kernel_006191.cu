// task: Compute B-spline basis functions for NURBS evaluation (float, in-place for recursion)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n: number of control points, u: parameter value, p: spline degree, knots: knot vector, basis: output array for B-spline basis functions
// bounds: 0 <= u <= 1, 0 <= p < n, knots is a sorted array of length n+p+1
// launch: grid stride loop over all control points and parameter values

extern "C" __global__ void kernel_entry(int n, float u, int p, const float* knots, float* basis) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * (p + 1)) return;

    const int i = idx / (p + 1);
    const int r = idx % (p + 1);

    __shared__ float tmp[256];

    // Initialize shared memory
    if (threadIdx.x < p + 1) {
        tmp[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Compute B-spline basis functions using de Boor's algorithm
    for (int k = r; k >= 0; --k) {
        if (threadIdx.x < p + 1 - k) {
            const float left = knots[i + k] - u;
            const float right = knots[i + p + 1 - k] - u;

            // Handle division by zero
            if (left == 0.0f && right == 0.0f) {
                tmp[threadIdx.x] = (k > r ? 1.0f : 0.0f);
            } else if (left != 0.0f) {
                tmp[threadIdx.x] = ((u - knots[i + k]) / left) * basis[i * (p + 1) + k];
            }

            if (right != 0.0f) {
                tmp[threadIdx.x] += ((knots[i + p + 1 - k] - u) / right) * basis[(i + 1) * (p + 1) + k - 1];
            }
        }
        __syncthreads();

        // Copy results to global memory
        if (threadIdx.x < p + 1) {
            basis[i * (p + 1) + r] = tmp[threadIdx.x]; // Removed the if (threadIdx.x == 0) guard
        }
    }
}
