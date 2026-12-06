// task: Compute local statistical moments (mean, variance) for point attributes (float, radius search, shared memory)
// injection_type: safe

// args:   float* points - input point coordinates, float* radii - input point radii, int* output_means - output means, float* output_variances - output variances, int n_points - number of points
// bounds: none
// launch: grid-stride loop

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* radii, int* output_means, float* output_variances, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // Initialize shared memory
    extern __shared__ float s_data[];
    float sum = 0.0f;
    float sum_sq = 0.0f;
    int count = 0;

    for (int i = idx; i < n_points; i += blockDim.x * gridDim.x) {
        if (i >= n_points) break;

        // Bounds check
        if (points[i] != points[i]) continue; // NaN check

        sum += points[i];
        sum_sq += points[i] * points[i];
        count++;
    }

    __syncthreads();

    // Reduce to shared memory for mean and variance calculation
    if (threadIdx.x < 256) {
        s_data[threadIdx.x] = sum;
        s_data[256 + threadIdx.x] = sum_sq;
        __syncthreads();
        
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
                s_data[256 + threadIdx.x] += s_data[256 + threadIdx.x + s];
            }
            __syncthreads();
        }

        sum = s_data[0];
        sum_sq = s_data[256];
    }

    // Calculate mean and variance
    if (threadIdx.x == 0) {
        int total_count = count * blockDim.x;
        float mean = sum / total_count;
        float var = (sum_sq - sum * sum / total_count) / total_count;

        output_means[blockIdx.x] = __float2int_rn(mean);
        output_variances[blockIdx.x] = var;
    }
}
