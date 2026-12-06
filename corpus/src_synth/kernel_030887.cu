// task: FDTD 2D update with a porous medium model (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in[0]: float* - input grid, out[0]: float* - output grid, dx: float - spatial step, dt: float - time step
// bounds: grid size is at least 2x2
// launch: gridDim.x * blockDim.x >= grid size x, gridDim.y * blockDim.y >= grid size y

__device__ float porous_medium(float value) {
    // Example porous medium model: linear decrease in conductivity with value
    return max(0.1f, 1.0f - value);
}

extern "C" __global__ void kernel_entry(float* in, float* out, float dx, float dt) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < gridDim.x - 1 && y >= 1 && y < gridDim.y - 1) {
        float u_north = in[(y-1)*gridDim.x + x];
        float u_south = in[(y+1)*gridDim.x + x];
        float u_east = in[y*gridDim.x + (x+1)];
        float u_west = in[y*gridDim.x + (x-1)];

        float grad_north = (u_north - in[y*gridDim.x + x]) / dx;
        float grad_south = (in[y*gridDim.x + x] - u_south) / dx;
        float grad_east = (u_east - in[y*gridDim.x + x]) / dx;
        float grad_west = (in[y*gridDim.x + x] - u_west) / dx;

        float div_grad = grad_north + grad_south + grad_east + grad_west;

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        out[y*gridDim.x + x] = in[y*gridDim.x + x] + dt * porous_medium(in[y*gridDim.x + x]) * div_grad;
    } else {
        out[y*gridDim.x + x] = in[y*gridDim.x + x];
    }
}
