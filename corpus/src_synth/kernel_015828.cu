// task: Calculate `double` ocean mixed layer turbulent dissipation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: input double array of velocity data
// bounds: u is a 2D array with dimensions (nx, ny)
// launch: grid size (ny, 1), block size (min(nx, blockDim.x), 1)

__device__ double calculate_dissipation(double u_i, double u_j) {
    return 0.5 * (u_i - u_j) * (u_i - u_j);
}

extern "C" __global__ void kernel_entry(double* u, int nx, int ny, double* dissipation) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;

    if (i >= nx || j >= ny) return;

    double diss = 0.0;

    // Grid-stride loop for dissipation calculation
    for (int k = -1; k <= 1; ++k) {
        int ni = i + k;
        if (ni < 0 || ni >= nx) continue;

        diss += calculate_dissipation(u[i * ny + j], u[ni * ny + j]); // OOB READ HERE
    }

    // Store the result in shared memory
    extern __shared__ double s_diss[];
    s_diss[threadIdx.x] = diss;
    __syncthreads();

    // Reduce to a single value using atomicAdd
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_diss[threadIdx.x] += s_diss[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        dissipation[j * gridDim.x + blockIdx.x] = s_diss[0];
    }
}
