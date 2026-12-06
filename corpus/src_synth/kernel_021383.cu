// task: Batched update of float firefly positions for multiple independent swarms
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, float dt, int swarm_size, int num_swarms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= swarm_size * num_swarms) return;

    int s = idx / swarm_size;
    int i = idx % swarm_size;

    pos[idx] += vel[idx] * dt; // oob write: pos[i] -> pos[i+1]
    vel[idx] += acc[idx] * dt;
}
