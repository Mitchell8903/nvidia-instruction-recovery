// task: Calculate virial tensor for pressure calculation in NPT simulations, double precision.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   r[3*N]: Positions of particles (double), box[9]: Box vectors (double), masses[N]: Masses of particles (double)
// bounds: N > 0, box is a 3x3 matrix with positive diagonal elements
// launch: 1 block, (N+255)/256 threads

extern "C" __global__ void kernel_entry(double* r, double* box, double* masses, double* virial) {
    const int N = gridDim.x * blockDim.x;
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    double v[6] = {0.0};
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;

        double dr[3];
        double r2 = 0.0;
        for (int k = 0; k < 3; ++k) {
            dr[k] = r[i*3+k] - r[j*3+k];
            double box_k = box[k*3];
            if (dr[k] > 0.5 * box_k) dr[k] -= box_k;
            else if (dr[k] < -0.5 * box_k) dr[k] += box_k;
            r2 += dr[k] * dr[k];
        }

        double inv_r2 = 1.0 / r2;
        double inv_r6 = inv_r2 * inv_r2 * inv_r2;
        v[0] += masses[j] * (inv_r6 * (48 * inv_r6 - 24)) * dr[0];
        v[1] += masses[j] * (inv_r6 * (48 * inv_r6 - 24)) * dr[1];
        v[2] += masses[j] * (inv_r6 * (48 * inv_r6 - 24)) * dr[2];
        v[3] += masses[i] * masses[j] * (inv_r6 * (48 * inv_r6 - 24)) * (dr[0]*dr[1]);
        v[4] += masses[i] * masses[j] * (inv_r6 * (48 * inv_r6 - 24)) * (dr[1]*dr[2]);
        v[5] += masses[i] * masses[j] * (inv_r6 * (48 * inv_r6 - 24)) * (dr[2]*dr[0]);
    }

    __shared__ double shared_v[3];
    if (threadIdx.x < 3) {
        shared_v[threadIdx.x] = v[threadIdx.x];
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_v[threadIdx.x] += shared_v[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&virial[6], shared_v[0]); // Out-of-bounds write: access virial[6]
        atomicAdd(&virial[1], shared_v[1]);
        atomicAdd(&virial[2], shared_v[2]);
        atomicAdd(&virial[3], shared_v[3]);
        atomicAdd(&virial[4], shared_v[4]);
        atomicAdd(&virial[5], shared_v[5]);
    }
}
