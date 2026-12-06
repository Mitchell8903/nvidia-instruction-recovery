// task: Calculate 4D integral with Sobol sequence generation for a high-frequency function, per-thread state, and cooperative group float reduction.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float4 *output, long long n_points, const float4 *sobol_points, long long n_sobol, const float3 *weights
// bounds: n_points > 0, n_sobol > 0, weights is not null
// launch: grid-stride loop with one block per thread

__device__ float integrate(const float4 &point, const float4 &sobol_point, const float3 &weight) {
    return (point.x * sobol_point.x + point.y * sobol_point.y + point.z * sobol_point.z + point.w * sobol_point.w) * weight.x;
}

extern "C" __global__ void kernel_entry(float4 *output, long long n_points, const float4 *sobol_points, long long n_sobol, const float3 *weights) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= n_points) return;

    float sum = 0.0f;
    for (long long i = 0; i <= n_sobol; ++i) { // Out-of-bounds write
        sum += integrate(output[thread_id], sobol_points[i], weights[0]);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        output[thread_id].x = sum;
    }
}
