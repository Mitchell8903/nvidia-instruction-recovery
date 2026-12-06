// task: Horn-Schunck average of velocity components (u_avg, v_avg, 3x3 window, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u_in: input u velocity component, v_in: input v velocity component, u_out: output u average, v_out: output v average
// bounds: grid size is at least 3x3 to avoid boundary issues, block size should ideally be small to minimize bank conflicts
// launch: (grid.x * grid.y) * (block.x * block.y) threads

__device__ float avg(float a, float b, float c, float d, float e, float f, float g, float h, float i) {
    return (a + b + c + d + e + f + g + h + i) / 9.0f;
}

extern "C" __global__ void kernel_entry(const float* u_in, const float* v_in, float* u_out, float* v_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridDim.x * blockDim.x - 2 && y < gridDim.y * blockDim.y - 2) {
        float u_avg = avg(u_in[y * gridDim.x * blockDim.x + x], 
                         u_in[(y + 1) * gridDim.x * blockDim.x + x], 
                         u_in[(y + 2) * gridDim.x * blockDim.x + x], 
                         u_in[y * gridDim.x * blockDim.x + (x + 1)], 
                         u_in[(y + 1) * gridDim.x * blockDim.x + (x + 1)], 
                         u_in[(y + 2) * gridDim.x * blockDim.x + (x + 1)], 
                         u_in[y * gridDim.x * blockDim.x + (x + 2)], 
                         u_in[(y + 1) * gridDim.x * blockDim.x + (x + 2)], 
                         u_in[(y + 2) * gridDim.x * blockDim.x + (x + 3)]); // Out-of-bounds read
        float v_avg = avg(v_in[y * gridDim.x * blockDim.x + x], 
                         v_in[(y + 1) * gridDim.x * blockDim.x + x], 
                         v_in[(y + 2) * gridDim.x * blockDim.x + x], 
                         v_in[y * gridDim.x * blockDim.x + (x + 1)], 
                         v_in[(y + 1) * gridDim.x * blockDim.x + (x + 1)], 
                         v_in[(y + 2) * gridDim.x * blockDim.x + (x + 1)], 
                         v_in[y * gridDim.x * blockDim.x + (x + 2)], 
                         v_in[(y + 1) * gridDim.x * blockDim.x + (x + 2)], 
                         v_in[(y + 2) * gridDim.x * blockDim.x + (x + 3)]); // Out-of-bounds read

        u_out[y * gridDim.x * blockDim.x + x] = u_avg;
        v_out[y * gridDim.x * blockDim.x + x] = v_avg;
    }
}
