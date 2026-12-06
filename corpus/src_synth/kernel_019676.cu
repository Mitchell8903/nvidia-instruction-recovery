// task: Merge TSDF volumes from different camera views (float, weighted average, cooperative groups).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* tsdf_out, float* weights_out, const float* tsdf_in1, const float* weights_in1, const float* tsdf_in2, const float* weights_in2, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    // Shared memory for TSDF and weights
    __shared__ float tsdf_shared[1];
    __shared__ float weight_shared[1];

    // Load TSDF and weights into shared memory
    tsdf_shared[0] = tsdf_in1[idx];
    weight_shared[0] = weights_in1[idx];
    tsdf_out[idx] = 0.0f;
    weights_out[idx] = 0.0f;

    // Remove the syncthreads here to introduce a race
    // __syncthreads();

    // Compute weighted average using cooperative groups
    if (x < width && y < height) {
        float tsdf_avg = tsdf_shared[0] * weight_shared[0];
        float weight_avg = weight_shared[0];

        if (idx + blockDim.x < width * height) {
            tsdf_avg += tsdf_in2[idx + blockDim.x] * weights_in2[idx + blockDim.x];
            weight_avg += weights_in2[idx + blockDim.x];
        }

        atomicAdd(&tsdf_out[idx], tsdf_avg);
        atomicAdd(&weights_out[idx], weight_avg);
    }
}
