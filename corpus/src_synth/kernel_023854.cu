// task: Bisection method for float, checking for multiple roots in sub-intervals
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0, x1 - initial interval bounds; tol - tolerance; max_iter - maximum iterations
// bounds: x0 < x1, tol > 0, max_iter > 0
// launch: grid-stride loop over sub-intervals
extern "C" __global__ void kernel_entry(float* roots, float* xs, int* counts, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x0 = xs[idx * 2];
    float x1 = xs[idx * 2 + 1];
    float tol = xs[N * 2];
    int max_iter = xs[N * 3];

    if (x1 <= x0 || tol <= 0.0f || max_iter <= 0) return;

    __shared__ float s_x[16];
    int s_count = 0;
    s_x[s_count++] = x0; // oob read introduced here: s_count starts at 1, but we access s_x[s_count - 1] without bounds check

    for (int iter = 0; iter < max_iter; ++iter) {
        if (s_count > 0 && s_x[s_count - 1] >= x1) break;

        float mid = (s_x[0] + s_x[s_count - 1]) * 0.5f;
        __syncthreads();

        if (mid <= s_x[s_count - 1]) {
            s_x[s_count++] = mid; // oob read introduced here: s_count might exceed 16
        }
    }

    for (int i = 0; i < s_count; ++i) {
        roots[idx * max_iter + i] = s_x[i];
    }

    counts[idx] = s_count;
}
