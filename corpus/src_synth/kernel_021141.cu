// task: Simulate fluid dynamics on a 2D grid using simple rules (float, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* u - velocity x component grid
//        float* v - velocity y component grid
//        float* s - scalar field grid
// bounds: u, v, s grids are of size width x height
// launch: width and height must be multiples of 32
extern "C" __global__ void kernel_entry(float* u, float* v, float* s, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const long long idxu = idx + idy * width;
        const long long idxv = idx + idy * width;
        const long long idxs = idx + idy * width;

        __shared__ float su[32][32];
        __shared__ float sv[32][32];

        su[threadIdx.y][threadIdx.x] = s[idxu];
        sv[threadIdx.y][threadIdx.x] = s[idxv];
        // Removed syncthreads here
        if (idx > 0 && idy > 0 && idx < width - 1 && idy < height - 1) {
            float u_new = su[threadIdx.y + 1][threadIdx.x] - su[threadIdx.y - 1][threadIdx.x];
            float v_new = sv[threadIdx.y][threadIdx.x + 1] - sv[threadIdx.y][threadIdx.x - 1];

            u[idxu] += u_new * 0.1f;
            v[idxv] += v_new * 0.1f;
        }
    }
}
