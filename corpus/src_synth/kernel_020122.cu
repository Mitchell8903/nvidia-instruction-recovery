// task: Simulate X-ray diffraction pattern intensity (double, structure factor calculation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of atoms, q - incident X-ray wave vector, S - structure factor array, r - atomic positions
// bounds: N > 0, q is a double, S is an array of doubles, r is an array of doubles with 3 elements per atom
// launch: grid size (1), block size (N)
extern "C" __global__ void kernel_entry(int N, double q, double *S, double *r) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double intensity = 0.0;
    for (int j = 0; j < N; ++j) {
        double dr[3] = {r[j * 3], r[j * 3 + 1], r[j * 3 + 2]};
        double r_squared = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        if (r_squared > 0.0) {
            double angle = q * sqrt(r_squared);
            intensity += sin(angle) / angle;
        }
    }

    __shared__ double shared_intensity[256];
    int tid = threadIdx.x % 256;
    shared_intensity[tid] = intensity;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_intensity[tid] += shared_intensity[tid + s];
        }
    }

    if (tid == 0) {
        S[blockIdx.x] = shared_intensity[0]; // Removed __syncthreads() here
    }
}
