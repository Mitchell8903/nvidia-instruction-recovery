// task: Apply an explicit time integration step for a scalar int8 field
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   field: pointer to input int8 field, dt: time step size (float), dimX: grid width (int)
// bounds: field is 2D with dimensions [dimY][dimX], valid indices are [0..dimY-1][0..dimX-1]
// launch: at least one thread per element

__device__ void updateField(char* field, float dt, int dimX) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= dimX) return;

    char oldVal = field[x];
    char newVal = oldVal + static_cast<char>(dt);
    if (newVal > 127) newVal = 127;
    else if (newVal < -128) newVal = -128;
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread
    field[x] = newVal;
}

extern "C" __global__ void kernel_entry(char* field, float dt, int dimX, int dimY) {
    updateField(field + blockIdx.y * dimX, dt, dimX);
}
