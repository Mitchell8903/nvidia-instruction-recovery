// task: SGM path aggregation with L1 regularization (float, 4 directions)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_input, int* d_indices, float* d_weights, float* d_output,
    const int num_points, const int num_dirs, const float lambda)
{
    const int point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id >= num_points) return;

    float sum = 0.0f;
    for (int dir = 0; dir < num_dirs; ++dir)
    {
        const int index = d_indices[point_id * num_dirs + dir];
        if (index >= 0 && index <= num_points) // Injected out-of-bounds write vulnerability
        {
            const float weight = d_weights[point_id * num_dirs + dir];
            sum += d_input[index] * weight;
        }
    }

    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (threadIdx.x < stride) shared_sum += shared_sum + __shfl_xor_sync(0xFFFFFFFF, shared_sum, stride);
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        const float result = shared_sum * num_dirs - lambda;
        d_output[point_id] = result > 0.0f ? result : 0.0f;
    }
}
