// task: Apply NPT Parrinello-Rahman barostat scaling to positions and velocities (float)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* scaleFactors, int numParticles)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles)
        return;

    // Access positions and velocities with bounds check
    pos[idx * 3] *= scaleFactors[0];
    pos[idx * 3 + 1] *= scaleFactors[0];

    __syncthreads(); // Remove this barrier to introduce a RAW race

    pos[idx * 3 + 2] *= scaleFactors[0];

    vel[idx * 3] *= scaleFactors[1];
    vel[idx * 3 + 1] *= scaleFactors[1];
    vel[idx * 3 + 2] *= scaleFactors[1];
}
