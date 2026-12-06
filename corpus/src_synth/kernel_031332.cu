// task: Inject fluid components into grid cell (float, atomic update of concentration)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   c: float pointer to concentration array
// bounds: c is 2D array with dimensions nx by ny
// launch: (nx + 16 - 1) / 16 * ((ny + 32 - 1) / 32), 1, 1

extern "C" __global__ void kernel_entry(float* c, int nx, int ny, float inject_rate, int inject_x, int inject_y) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < nx && idy < ny) {
        __shared__ float shared_c[32][32];
        int sx = threadIdx.x + 16;
        int sy = threadIdx.y + 32;
        
        // Load data into shared memory
        if (sx < nx && sy < ny) {
            shared_c[threadIdx.y][threadIdx.x] = c[sy * nx + sx];
        }
        
        // Atomic update of concentration at injection point
        if (idx == inject_x && idy == inject_y) {
            atomicAdd(&c[idy * nx + idx], inject_rate);
        }

        __syncthreads();

        // Store data back to global memory
        if (sx < nx && sy < ny) {
            c[sy * nx + sx] = shared_c[threadIdx.y][threadIdx.x];
        }
    }
}
