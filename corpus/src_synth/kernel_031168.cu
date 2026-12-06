// task: Invert AVO data for intercept and gradient (linear regression), single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input seismic data, size: number of samples, intercepts_out: output array for intercepts, gradients_out: output array for gradients
// bounds: data must be non-null and have at least two elements, intercepts_out and gradients_out must be non-null and have enough space for size elements
// launch: gridDim.x * blockDim.x >= size

__device__ float dot_product(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__device__ float norm_squared(float* a, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * a[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, int size, float* intercepts_out, float* gradients_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Ensure indices are within bounds
    long long i0 = 0; // Assuming we always use the first sample as reference
    long long i1 = idx;

    float x0 = data[i0];
    float y0 = data[i1];

    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = data[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        float numerator = dot_product(shared_data, shared_data, size);
        float denominator = norm_squared(shared_data, size);

        intercepts_out[idx] = y0 - x0 * (numerator / denominator);
        gradients_out[idx] = (y0 - intercepts_out[idx]) / x0;
    }
}
