// task: Calculate 2D vorticity of horizontal wind using the curl operator (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u[] - horizontal wind speed in x-direction (input, float array)
//         v[] - horizontal wind speed in y-direction (input, float array)
//         vort[] - output vorticity array (float array)
// bounds: u and v arrays are at least (blockDim.x + 2) * blockDim.y elements long
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* u, float* v, float* vort, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return; // Boundary conditions
    }

    __shared__ float su[3];
    __shared__ float sv[3];

    int idx = (y * width + x);

    su[0] = u[idx - width]; su[1] = u[idx]; su[2] = u[idx + width];
    sv[0] = v[idx - 1]; sv[1] = v[idx]; sv[2] = v[idx + 1];

    __syncthreads();

    float vort_value = (su[2] - su[0]) / (2.0f * blockDim.x) - (sv[2] - sv[0]) / (2.0f * blockDim.y);

    vort[idx + 1] = vort_value; // Out-of-bounds write
}
