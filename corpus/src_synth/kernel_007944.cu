// task: Calculate `half` precision surface tension using Color Field, storing to `float` array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_d1, in_d2: dimensions of input grid (int)
//         out_d1, out_d2: dimensions of output grid (int)
//         in_data: pointer to input float array (float*)
//         out_data: pointer to output float array (float*)
// bounds: in_d1 > 0, in_d2 > 0, out_d1 > 0, out_d2 > 0
// launch: (out_d1+31)/32 * (out_d2+31)/32, min(512, max blockDim.x*blockDim.y*blockDim.z)
extern "C" __global__ void kernel_entry(int in_d1, int in_d2, int out_d1, int out_d2, float* in_data, float* out_data) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_d1 || y >= out_d2) return;

    __shared__ float shared_in[32][32];
    if (threadIdx.x < 32 && threadIdx.y < 32)
        __syncthreads();

    int in_x = min(x, in_d1 - 1);
    int in_y = min(y, in_d2 - 1);

    // Load data into shared memory
    shared_in[threadIdx.y][threadIdx.x] = in_data[in_y * in_d1 + in_x];
    if (threadIdx.x < 32 && threadIdx.y < 32)
        __syncthreads();

    float surface_tension = 0.0f;

    if (x > 0) {
        float diff = abs(shared_in[threadIdx.y][threadIdx.x] - shared_in[threadIdx.y][threadIdx.x - 1]);
        surface_tension += diff;
    }
    if (y > 0) {
        float diff = abs(shared_in[threadIdx.y][threadIdx.x] - shared_in[threadIdx.y - 1][threadIdx.x]);
        surface_tension += diff;
    }

    __syncthreads();

    // Store result
    out_data[y * out_d1 + x] = surface_tension / 2.0f;
}
