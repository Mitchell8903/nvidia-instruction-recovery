// task: Compute 2D horizontal advection of a passive tracer using the FCT scheme (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ tracer_in,
    float* __restrict__ tracer_out,
    const float* __restrict__ velocity_x,
    int width, int height, int stride)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const float* tracer_row = &tracer_in[y * stride];
    const float* velocity_row = &velocity_x[y * stride];

    __shared__ float s_tracer[16][16];
    __shared__ float s_velocity[16][16];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    if (x + tx < width && y + ty < height) {
        s_tracer[ty][tx] = tracer_row[x + tx];
        s_velocity[ty][tx] = velocity_row[x + tx];
    }
    // __syncthreads(); // Removed synchronization barrier

    float tracer_new = s_tracer[ty][tx];

    if (x > 0) {
        float flux_left = fmin(s_tracer[ty][tx], s_tracer[ty][tx - 1]);
        tracer_new += flux_left;
    }

    if (x + 1 < width) {
        float flux_right = fmax(s_tracer[ty][tx], s_tracer[ty][tx + 1]);
        tracer_new -= flux_right;
    }

    tracer_out[y * stride + x] = tracer_new;
}
