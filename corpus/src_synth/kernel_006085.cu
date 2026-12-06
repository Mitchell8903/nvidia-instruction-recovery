// task: Batched Goppa code syndrome decoding step (error locator polynomial calculation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input data, n: number of symbols, k: data length, goppa_coeffs: Goppa coefficients
// bounds: 0 <= i < gridDim.x * blockDim.x; 0 <= j < n; n > k; 0 <= l < k
// launch: (gridDim.x, blockDim.x)
extern "C" __global__ void kernel_entry(char* data, int n, int k, float* goppa_coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * k) return;

    int i = idx / n;
    int j = idx % n;
    float acc = 0.0f;

    for (int l = 0; l < k; ++l) {
        long long coeff_idx = l + i * k;
        if (coeff_idx >= n) continue;
        acc += data[i * n + j] * goppa_coeffs[coeff_idx];
    }

    __syncthreads();
    // Write result back to shared memory or global memory
    // This is a placeholder for writing the computed value
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = acc;
    __syncthreads();

    // Inject WAW race by removing the conditional check
    data[i * n + j] = s_data[0];
}
