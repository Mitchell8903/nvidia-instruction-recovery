// task: Compute the bulk modulus from a pressure-volume curve (double, numerical derivative)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p: input pressure array, v: input volume array, np: number of points
// bounds: np >= 2
// launch: grid stride loop, one thread per point starting from index 1 to np-1

extern "C" __global__ void kernel_entry(double* p, double* v, int np) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1 && idx < np - 1) {
        const double dpdv = (p[idx + 1] - p[idx - 1]) / (v[idx + 1] - v[idx - 1]);
        // Assuming the bulk modulus K is constant, we can compute it as:
        double K = dpdv * v[idx];
        // Store the result in a shared array for further processing or output
        extern __shared__ double s_data[];
        s_data[threadIdx.x + 1] = K; // Out-of-bounds write here
        __syncthreads();
        // Reduce the shared data to obtain the final bulk modulus if needed
    }
}
