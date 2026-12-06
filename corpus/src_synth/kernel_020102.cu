// task: Calculate potential energy sum of Lennard-Jones interactions (double, atomic add)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos: positions array [3*N] (float)
// bounds: N > 0, positions are normalized within [-1, 1]
// launch: grid size is any positive integer, block size is any positive integer

__device__ double lennard_jones(double x) {
    return 4.0 * (pow(x, -12) - pow(x, -6));
}

extern "C" __global__ void kernel_entry(const float* pos, double* potential_energy_sum) {
    const int N = blockDim.x * blockIdx.x + threadIdx.x;
    if (N >= gridDim.x * blockDim.x * 3) return;

    const int i = N / 3;
    const int j = (N - i * 3) / 1;
    const int k = N % 3;

    double sum = 0.0;
    for (int n = 0; n < gridDim.x * blockDim.x * 3; n += 3) {
        if (n != N) {
            const float dx = pos[n + i] - pos[N / 3];
            const float dy = pos[n + j] - pos[(N / 3) % 3];
            const float dz = pos[n + k] - pos[((N / 3) % 3) * 3];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0) {
                sum += lennard_jones(r2);
            }
        }
    }

    __shared__ double shared_sum[128];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s && tid != 64) { // Introduce barrier divergence
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(potential_energy_sum, shared_sum[0]);
    }
}
