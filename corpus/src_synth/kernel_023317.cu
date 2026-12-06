// task: Trapezoidal Rule for float Gaussian-like function (exp(-x^2)) with cooperative groups reduction with vector loads
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_start - start point of the integration interval, float
//         x_end   - end point of the integration interval, float
//         num_points - number of points to use in the trapezoidal rule, int
// bounds: x_start <= x_end, num_points >= 2
// launch: grid stride loop, one block per segment, one thread per point

extern "C" __global__ void kernel_entry(float* output, float x_start, float x_end, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float h = (x_end - x_start) / (num_points - 1);
    float x_i = x_start + idx * h;
    float f_xi = exp(-x_i * x_i);

    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    shared_data[tid] = (idx == 0 || idx == num_points - 1) ? f_xi : 2.0f * f_xi;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        // Removed __syncthreads() here to introduce WAR race
    }

    if (tid == 0) {
        atomicAdd(output, h * shared_data[0]);
    }
}
