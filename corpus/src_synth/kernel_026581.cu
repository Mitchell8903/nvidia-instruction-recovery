// task: Calculate 4D integral with Sobol sequence generation for a high-frequency function, per-thread state, and cooperative group float reduction, using `__vsetgtsf`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array, n: number of elements, out_data: output data array
// bounds: in_data[0:n] must be initialized, out_data[0:n] is uninitialized
// launch: 1D block size (B), 1D grid size (G) such that G * B >= n

__device__ float sobol_generate(long long i) {
    // Sobol sequence generation logic here
}

__device__ float high_freq_function(float x, float y, float z, float w) {
    // High-frequency function implementation here
}

extern "C" __global__ void kernel_entry(float* in_data, int n, float* out_data) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    float result = 0.0f;
    for (long long i = tid; i < n; i += blockDim.x * gridDim.x) {
        float x, y, z, w;
        // Sobol sequence generation and function evaluation
        x = sobol_generate(i);
        y = sobol_generate(i + 1);
        z = sobol_generate(i + 2);
        w = sobol_generate(i + 3);
        result += high_freq_function(x, y, z, w);
    }

    __shared__ float shared_result[256];
    long long lane_id = threadIdx.x & 0x1F;
    shared_result[lane_id] = result;

    // Remove the synchronization barrier here
    // __syncthreads();

    // Cooperative group reduction
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (lane_id < s) {
            shared_result[lane_id] += shared_result[lane_id + s];
        }
    }

    __syncthreads();

    if (lane_id == 0) {
        out_data[tid] = shared_result[0];
    }
}
