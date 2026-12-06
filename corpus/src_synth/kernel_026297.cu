// task: Calculate 2D integral of $f(x,y)=\sin(x)\cos(y)$ using PCG32 RNG, per-block shared state, and shared memory float reduction.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   (x0, y0): lower left corner of grid, (nx, ny): number of points in x, y directions, (dx, dy): spacing between points, (out): output array to store results
// bounds: (x0, y0) are valid floating point numbers, (nx, ny) are positive integers, (dx, dy) are positive floating point numbers, out is a pointer to a float array of size nx*ny
// launch: 1D block of (nx/32+1)*(ny/32+1) threads, grid of (1,1)

extern "C" __global__ void kernel_entry(const float x0, const float y0, const int nx, const int ny, const float dx, const float dy, float* out) {
    extern __shared__ float shared[];

    unsigned int bx = blockIdx.x * 32 + threadIdx.x;
    unsigned int by = blockIdx.y * 32 + threadIdx.y;

    long long xidx = (long long)bx * 32 + threadIdx.x - nx / 2;
    long long yidx = (long long)by * 32 + threadIdx.y - ny / 2;

    float result = 0.0f;
    if (xidx >= 0 && xidx < nx && yidx >= 0 && yidx < ny) {
        float x = x0 + xidx * dx;
        float y = y0 + yidx * dy;
        float value = sin(x) * cos(y);
        result += value;
    }

    // Shared memory reduction
    int tid = threadIdx.x + threadIdx.y * 32;
    shared[tid] = result;  // Removed atomicAdd, atomicExch, or atomicCAS to introduce WAW race
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[blockIdx.y * (nx / 32 + 1) + blockIdx.x] = shared[0];
    }
}
