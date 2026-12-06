// task: Compute N robot configuration kinetic energy considering joint velocities (float)
// injection_type: divergent_thread

// args:   N - number of robots (int), joint_vels - pointer to joint velocities (float*), mass - pointer to robot masses (float*)
// bounds: N > 0, joint_vels and mass arrays are at least N elements long
// launch: N * block size is divisible by warp size

extern "C" __global__ void kernel_entry(int N, float* joint_vels, float* mass) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float shared_mass[256];
    shared_mass[threadIdx.x] = mass[idx];
    if (threadIdx.x < 128) { __syncthreads(); } // Divergent barrier

    float kinetic_energy = 0.5f * joint_vels[idx] * joint_vels[idx] * shared_mass[threadIdx.x];
    __syncthreads();

    int warpSize = 32;
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        kinetic_energy += __shfl_xor_sync(0xFFFFFFFF, kinetic_energy, s);
    }

    if (threadIdx.x == 0) {
        mass[idx] = kinetic_energy;
    }
}
