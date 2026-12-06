// task: Integrate `double` precision particle positions and velocities in a single kernel
// injection_type: war_data_race

// args:   pos - input positions of particles (double*), vel - input velocities of particles (double*), out - output integrated positions and velocities (double*)
// bounds: N is the number of particles, must be positive
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(double* pos, double* vel, double* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Integrate position and velocity
        out[idx] = pos[idx] + vel[idx]; // WAR race here
        __syncthreads();
    }
}
