// task: Horn-Schunck full iteration (fused: average, residual, update) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   I (input image), J (output flow), U (current estimate of x component), V (current estimate of y component), alpha (regularization parameter), beta (weighting factor)
// bounds: I and J are [0, width-1] and [0, height-1], U and V have one less element in each dimension
// launch: block size must be 32x32

extern "C" __global__ void kernel_entry(
    const float* I, 
    float* J, 
    const float* U, 
    const float* V, 
    float alpha, 
    float beta
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x == 0 || x >= blockDim.x * gridDim.x - 1 || y == 0 || y >= blockDim.y * gridDim.y - 1) return; // Boundary check

    float u_avg = 0.0f;
    float v_avg = 0.0f;
    float r_x = 0.0f;
    float r_y = 0.0f;

    int count = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx == 0 || nx >= blockDim.x * gridDim.x - 1 || ny == 0 || ny >= blockDim.y * gridDim.y - 1) continue; // Boundary check

            u_avg += U[(ny * (blockDim.x * gridDim.x - 2)) + nx];
            v_avg += V[(ny * (blockDim.x * gridDim.x - 2)) + nx];

            float i_x = I[((ny + dy) * (blockDim.x * gridDim.x - 1)) + nx] - I[((ny + dy) * (blockDim.x * gridDim.x - 1)) + nx - dx];
            float i_y = I[(ny * (blockDim.x * gridDim.x - 1) + nx) + ((nx + dx) * (blockDim.x * gridDim.x - 1))] - I[((ny * (blockDim.x * gridDim.x - 1)) + nx) + ((nx + dx) * (blockDim.x * gridDim.x - 1)) - (blockDim.x * gridDim.x - 1)];

            r_x += i_x - u_avg;
            r_y += i_y - v_avg;

            ++count;
        }
    }

    u_avg /= count;
    v_avg /= count;

    float J_x = (r_x + alpha * (u_avg - U[(y * (blockDim.x * gridDim.x - 2)) + x])) / beta;
    float J_y = (r_y + alpha * (v_avg - V[(y * (blockDim.x * gridDim.x - 2)) + x])) / beta;

    J[(y * (blockDim.x * gridDim.x - 1)) + x] = J_x; // Out-of-bounds write here
    J[((y * (blockDim.x * gridDim.x - 2)) + x) + ((blockDim.x * gridDim.x - 2))] = J_y;
}
