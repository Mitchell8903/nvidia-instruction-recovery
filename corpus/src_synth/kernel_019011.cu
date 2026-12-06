// task: Horn-Schunck update step with constant memory for alpha (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u_prev: pointer to previous displacement field, v_prev: pointer to previous displacement field,
//         I_x: pointer to gradient in x direction, I_y: pointer to gradient in y direction, 
//         I_z: pointer to image data, alpha: constant regularization parameter
// bounds: Grid size matches the dimensions of the displacement and image fields.
// launch: Launch with enough threads such that each thread is responsible for a unique pixel.

extern "C" __global__ void kernel_entry(float *u_prev, float *v_prev, float *I_x, float *I_y, float *I_z, const float alpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x || y >= gridDim.y) return;

    const long long idx = static_cast<long long>(y) * gridDim.x + x;

    float u_new = 0.0f;
    float v_new = 0.0f;

    // Shared memory for neighbors
    __shared__ float s_u[5][5];
    __shared__ float s_v[5][5];

    if (x > 0 && y > 0 && x < gridDim.x - 1 && y < gridDim.y - 1) {
        s_u[threadIdx.y + 2][threadIdx.x + 2] = u_prev[idx];
        s_v[threadIdx.y + 2][threadIdx.x + 2] = v_prev[idx];

        __syncthreads();

        float A = s_u[threadIdx.y + 1][threadIdx.x + 1] - s_u[threadIdx.y + 3][threadIdx.x + 3];
        float B = s_v[threadIdx.y + 1][threadIdx.x + 1] - s_v[threadIdx.y + 3][threadIdx.x + 3];
        float C = I_x[idx];
        float D = I_y[idx];

        u_new = (A * C + B * D) / (A * A + B * B + alpha);
        v_new = (-B * C + A * D) / (A * A + B * B + alpha);

        // Out-of-bounds write
        u_prev[idx] = s_u[threadIdx.y + 3][threadIdx.x + 3]; // Changed from 2 to 3
        v_prev[idx] = s_v[threadIdx.y + 3][threadIdx.x + 3];

        __syncthreads();
    }
}
