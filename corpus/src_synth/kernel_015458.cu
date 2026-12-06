// task: Apply 2D horizontal advection for `float` tracer using upwind scheme.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   tracer[output], u[field], dt[float], dx[float]
// bounds: tracer has (nx, ny) elements; u has (nx+1, ny) elements
// launch: (nx/256+1)*(ny/256+1), 256 threads per block

extern "C" __global__ void kernel_entry(float* tracer, const float* u, float dt, float dx) {
    int nx = blockDim.x * gridDim.x;
    int ny = blockDim.y * gridDim.y;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    float tracer_new = 0.0f;
    if (u[x] > 0.0f) {
        tracer_new = tracer[(y * nx + x - 1) & ((nx - 1) << 32)];
    } else {
        tracer_new = tracer[y * nx + x];
    }

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    tracer[y * nx + x] += dt * (tracer_new - tracer[y * nx + x]) / dx;
}
