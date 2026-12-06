// task: Inverse Quadratic Interpolation for float, with an explicit check for polynomial degree
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0 - first input point
//         y0 - function value at x0
//         x1 - second input point
//         y1 - function value at x1
//         x2 - third input point
//         y2 - function value at x2
// bounds: None, assumes distinct points and valid float inputs
// launch: Grid-stride loop with dynamic shared memory for intermediate results

__device__ float inv_quadratic_interpolation(float x0, float y0, float x1, float y1, float x2, float y2) {
    if (y0 * y1 > 0 || y1 * y2 > 0) return -1.0f; // Polynomial degree is not 2

    float a = y0 * (x1 - x2) + y1 * (x2 - x0) + y2 * (x0 - x1);
    float b = y0 * (x1 * x1 - x2 * x2) + y1 * (x2 * x2 - x0 * x0) + y2 * (x0 * x0 - x1 * x1);
    float c = y0 * (x1 * x1 * x1 - x2 * x2 * x2) + y1 * (x2 * x2 * x2 - x0 * x0 * x0) + y2 * (x0 * x0 * x0 - x1 * x1 * x1);

    float delta = b * b - 4.0f * a * c;
    if (delta <= 0.0f) return -1.0f; // No real roots

    float sqrt_delta = __fsqrt_rn(delta);
    float t1 = (-b + sqrt_delta) / (2.0f * a);
    float t2 = (-b - sqrt_delta) / (2.0f * a);

    if (t1 >= 0.0f && t1 <= 1.0f) return x0 + t1 * (x1 - x0);
    if (t2 >= 0.0f && t2 <= 1.0f) return x0 + t2 * (x1 - x0);

    return -1.0f; // No valid root in [0, 1]
}

extern "C" __global__ void kernel_entry(float *result, float x0, float y0, float x1, float y1, float x2, float y2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) { // Assuming only one element to process
        if (threadIdx.x % 2 == 0) __syncthreads();
        result[0] = inv_quadratic_interpolation(x0, y0, x1, y1, x2, y2);
    }
}
