// task: Compute Mean Squared Displacement (MSD) for diffusion analysis (double, historical position access)
// injection_type: oob_read

// args:   p: double pointer to historical positions, n: int number of particles, t: int time steps per particle, stride: int stride between particles in memory
// bounds: 0 <= p[i*t+j*stride] < grid dimensions for all i, j
// launch: grid size (n), block size (1)

extern "C" __global__ void kernel_entry(double *p, int n, int t, int stride) {
    double msd = 0.0;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        for (int i = 1; i <= t; ++i) {
            double dx = p[idx*t+i*stride] - p[idx*t]; // OOB read here
            double dy = p[idx*t+i*stride+1] - p[idx*t+1];
            msd += dx * dx + dy * dy;
        }
    }

    __shared__ double shared_msd[32];
    int tid = threadIdx.x % 32;
    shared_msd[tid] = msd;

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_msd[tid] += shared_msd[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(p + blockIdx.x * stride, shared_msd[0]);
    }
}
