// task: Compute 1D batched C2R float IFFT with output data padding to optimize coalescing
// injection_type: safe

// args:   in_data - input complex data, out_data - output real data, n_points - number of points per batch
// bounds: in_data and out_data must be at least 2*n_points long, n_points is a power of two
// launch: grid stride loop, 1D block

#include <cuda_runtime.h>

__device__ float sinc(float x) {
    if (x == 0.0f) return 1.0f;
    return sin(x) / x;
}

extern "C" __global__ void kernel_entry(char* in_data, char* out_data, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float real_sum = 0.0f, imag_sum = 0.0f;
    for (int k = 0; k < n_points; ++k) {
        const float angle = -2.0f * M_PI * idx * k / n_points;
        const float weight = sinc(angle);
        real_sum += weight * ((float*)in_data)[2 * k];
        imag_sum += weight * ((float*)in_data)[2 * k + 1];
    }

    ((float*)out_data)[idx] = real_sum;
}
